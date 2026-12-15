"""The Hy4-flash attention-sink route on H20-3e: which configurations may take it,
and that `_forward_flashmla_sparse` hands exactly those calls to it."""

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _h20_sink_route_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

HY4F = "HYV4FlashForConditionalGeneration"


@pytest.mark.parametrize(
    "arch,name,sm,deterministic,expected",
    [
        (HY4F, "NVIDIA H20-3e", 9, False, True),
        (HY4F, "NVIDIA H20-3e", 9, True, False),
        # Not measured: the 96 GB H20, other Hopper parts and newer GPUs.
        (HY4F, "NVIDIA H20", 9, False, False),
        (HY4F, "NVIDIA H200", 9, False, False),
        (HY4F, "NVIDIA H100 80GB HBM3", 9, False, False),
        (HY4F, "NVIDIA B200", 10, False, False),
        # Other sink models on the same GPU.
        ("HYV4ForCausalLM", "NVIDIA H20-3e", 9, False, False),
        ("Ernie5_5_MoeForCausalLM", "NVIDIA H20-3e", 9, False, False),
    ],
)
def test_gate_admits_only_hy4_flash_on_h20_3e(arch, name, sm, deterministic, expected):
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
    with envs.SGLANG_DSA_H20_SINK_TRITON.override(False):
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


def _call(backend, heads, width, kv_dtype=torch.bfloat16, sink=True):
    q = torch.zeros(4, heads, 576, dtype=torch.bfloat16)
    kv = torch.zeros(16, 1, 576, dtype=kv_dtype)
    out = backend._forward_flashmla_sparse(
        q_all=q,
        kv_cache=kv,
        v_head_dim=512,
        page_table_1=torch.zeros(4, width, dtype=torch.int32),
        sm_scale=1.0,
        topk_length=torch.full((4,), width, dtype=torch.int32),
        attn_sink=torch.zeros(heads) if sink else None,
    )
    assert tuple(out.shape) == (4, heads, 512)


@pytest.mark.parametrize(
    "heads,width,kv_dtype,sink,expected",
    [
        # Measured TP=4 layer types: DSA, DFly draft, sliding window.
        (8, 2048, torch.bfloat16, True, "triton"),
        (8, 2176, torch.bfloat16, True, "triton"),
        (16, 512, torch.bfloat16, True, "triton"),
        # TP=8 / TP=2 shapes, an FP8 pool and sink-free calls keep FlashMLA.
        (8, 512, torch.bfloat16, True, "flashmla"),
        (4, 2048, torch.bfloat16, True, "flashmla"),
        (16, 2048, torch.bfloat16, True, "flashmla"),
        (8, 2048, torch.float8_e4m3fn, True, "flashmla"),
        (8, 2048, torch.bfloat16, False, "flashmla"),
    ],
)
def test_flashmla_sparse_dispatch(heads, width, kv_dtype, sink, expected):
    backend, calls = _backend(route=True)
    _call(backend, heads, width, kv_dtype, sink)
    assert calls == [expected]


def test_backend_without_init_keeps_flashmla():
    backend, calls = _backend(route=False)
    _call(backend, 8, 2048)
    assert calls == ["flashmla"]
