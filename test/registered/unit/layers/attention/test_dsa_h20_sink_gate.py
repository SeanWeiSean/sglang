"""The Hy4-flash attention-sink route on H20-family GPUs: which configurations
may take it, how it selects split-K / union parameters, and that
`_forward_flashmla_sparse` hands exactly those calls to it."""

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _h20_sink_decode_kv_splits,
    _h20_sink_prefill_union,
    _h20_sink_route_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

HY4F = "HYV4FlashForConditionalGeneration"


@pytest.mark.parametrize(
    "arch,name,sm,deterministic,expected",
    [
        (HY4F, "NVIDIA H20-3e", 9, False, True),
        (HY4F, "NVIDIA H20", 9, False, True),
        (HY4F, "NVIDIA H20 96GB", 9, False, True),
        (HY4F, "NVIDIA H20-3e", 9, True, False),
        # SKU boundary: H200, other Hopper parts and newer GPUs stay on FlashMLA.
        (HY4F, "NVIDIA H200", 9, False, False),
        (HY4F, "NVIDIA H200 SXM", 9, False, False),
        (HY4F, "NVIDIA H100 80GB HBM3", 9, False, False),
        (HY4F, "NVIDIA B200", 10, False, False),
        (HY4F, "NVIDIA H20-3e", 10, False, False),
        # Other sink models and missing arch on the same GPU.
        ("", "NVIDIA H20-3e", 9, False, False),
        ("HYV4ForCausalLM", "NVIDIA H20-3e", 9, False, False),
        ("Ernie5_5_MoeForCausalLM", "NVIDIA H20-3e", 9, False, False),
    ],
)
def test_gate_admits_only_hy4_flash_on_h20(arch, name, sm, deterministic, expected):
    assert (
        _h20_sink_route_enabled(
            model_arch=arch,
            device_name=name,
            device_sm_major=sm,
            deterministic=deterministic,
        )
        is expected
    )


def test_env_switch_disables_the_route():
    with envs.SGLANG_ENABLE_DSA_H20_SINK_TRITON.override(False):
        assert not _h20_sink_route_enabled(
            model_arch=HY4F,
            device_name="NVIDIA H20-3e",
            device_sm_major=9,
            deterministic=False,
        )


def _backend(route: bool):
    """A backend whose two kernel entries only record which one ran."""
    backend = object.__new__(DeepseekSparseAttnBackend)
    if route:
        backend._h20_sink_route = True
    backend.dsa_index_topk = 2048
    backend.sparse_prefill_small_heads = False
    backend.flashmla_sparse_head_padding = 64
    backend._sink_pad_cache = {}
    calls = []

    def triton_route(*, q_all, v_head_dim, **_):
        calls.append("triton")
        return q_all.new_zeros(*q_all.shape[:2], v_head_dim)

    def flashmla(*, q, d_v, **_):
        calls.append("flashmla")
        return q.new_zeros(*q.shape[:2], d_v), None, None

    backend._forward_h20_sink_small_heads = triton_route
    backend._call_flash_mla_sparse_fwd = flashmla
    return backend, calls


def _call(
    backend,
    heads,
    width,
    kv_dtype=torch.bfloat16,
    sink=True,
    *,
    kv=None,
    sink_dtype=torch.float32,
):
    q = torch.zeros(4, heads, 576, dtype=torch.bfloat16)
    if kv is None:
        kv = torch.zeros(16, 1, 576, dtype=kv_dtype)
    out = backend._forward_flashmla_sparse(
        q_all=q,
        kv_cache=kv,
        v_head_dim=512,
        page_table_1=torch.zeros(4, width, dtype=torch.int32),
        sm_scale=1.0,
        topk_length=torch.full((4,), width, dtype=torch.int32),
        attn_sink=torch.zeros(heads, dtype=sink_dtype) if sink else None,
    )
    assert tuple(out.shape) == (4, heads, 512)


@pytest.mark.parametrize(
    "heads,width,kv_dtype,sink,expected",
    [
        # TP=4, TP=8 and TP=2 small-head layer shapes (DSA, DFly draft, SWA).
        (8, 2048, torch.bfloat16, True, "triton"),
        (8, 2176, torch.bfloat16, True, "triton"),
        (16, 512, torch.bfloat16, True, "triton"),
        (4, 2048, torch.bfloat16, True, "triton"),
        (8, 512, torch.bfloat16, True, "triton"),
        (16, 2048, torch.bfloat16, True, "triton"),
        (32, 512, torch.bfloat16, True, "triton"),
        # Full 64-head (no FlashMLA head padding), FP8 KV and sink-free calls.
        (64, 512, torch.bfloat16, True, "flashmla"),
        (8, 2048, torch.float8_e4m3fn, True, "flashmla"),
        (8, 2048, torch.bfloat16, False, "flashmla"),
    ],
)
def test_flashmla_sparse_dispatch(heads, width, kv_dtype, sink, expected):
    backend, calls = _backend(route=True)
    _call(backend, heads, width, kv_dtype, sink)
    assert calls == [expected]


def test_flashmla_sparse_dispatch_kv_layout_and_sink_dtype_guards():
    # Ragged 2D contiguous KV is accepted; strided or multi-row paged KV pools
    # and non-fp32 sinks stay on FlashMLA rather than triggering a full-pool copy.
    backend, calls = _backend(route=True)
    _call(backend, 8, 2048, kv=torch.zeros(16, 576, dtype=torch.bfloat16))
    strided_kv = torch.zeros(16, 2, 576, dtype=torch.bfloat16)[:, :1, :]
    assert not strided_kv.is_contiguous()
    _call(backend, 8, 2048, kv=strided_kv)
    _call(backend, 8, 2048, kv=torch.zeros(16, 64, 576, dtype=torch.bfloat16))
    _call(backend, 8, 2048, sink_dtype=torch.bfloat16)
    assert calls == ["triton", "flashmla", "flashmla", "flashmla"]


@pytest.mark.parametrize(
    "heads,width,expected",
    [
        # Measured TP=4 shapes.
        (8, 2048, 2),
        (16, 512, 4),
        (8, 2176, 0),
        # TP=8 and TP=2 shapes.
        (4, 2048, 4),
        (8, 512, 4),
        (16, 2048, 2),
        (32, 512, 2),
        # Tile bounds and non-power-of-two guards.
        (2, 512, 0),
        (12, 512, 0),
        (8, 0, 0),
        (8, 4096, 0),
    ],
)
def test_prefill_union_selection(heads, width, expected):
    assert _h20_sink_prefill_union(heads, width) == expected


def test_decode_kv_splits_accounts_for_head_blocks():
    # BLOCK_H=16 gives H=32 two head blocks per row, so it needs half the splits
    # of H=16 at the same row count and stays bounded by max splits.
    assert _h20_sink_decode_kv_splits(6, 8, 2048, 78, 64) == 16
    assert _h20_sink_decode_kv_splits(40, 16, 2048, 78, 64) == 2
    assert _h20_sink_decode_kv_splits(40, 32, 2048, 78, 64) == 1
    assert _h20_sink_decode_kv_splits(0, 8, 2048, 78, 64) == 1


def test_backend_without_init_keeps_flashmla():
    backend, calls = _backend(route=False)
    _call(backend, 8, 2048)
    assert calls == ["flashmla"]
