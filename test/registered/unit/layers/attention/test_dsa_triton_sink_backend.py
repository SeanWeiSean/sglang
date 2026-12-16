# SPDX-License-Identifier: Apache-2.0
"""Resolution, validation, and H20 tuning policy for explicit Triton DSA
backends (`--dsa-prefill-backend triton_sparse_mla` and
`--dsa-decode-backend triton`) on models with learnable attention sinks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_override_base import ResolvedView
from sglang.srt.arg_groups.overrides import _dsa_split_backend_resolution
from sglang.srt.layers.attention.dsa_backend import (
    _h20_decode_kv_splits,
    _h20_prefill_union,
    _validate_triton_decode_backend,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HY4F = "HYV4FlashForConditionalGeneration"


def _resolve_sink(
    *,
    arch: str = HY4F,
    device_name: str = "NVIDIA H20-3e",
    sm: tuple[int, int] = (9, 0),
    kv_cache_dtype: str = "bfloat16",
    tp_size: int = 4,
    deterministic: bool = False,
    dsa_prefill_backend=None,
    dsa_decode_backend=None,
    num_attention_heads: int = 32,
    swa_num_attention_heads: int | None = 64,
    is_hip: bool = False,
):
    hf = SimpleNamespace(
        architectures=[arch],
        learnable_sink=True,
        index_topk=2048,
        num_attention_heads=num_attention_heads,
        swa_num_attention_heads=swa_num_attention_heads,
    )
    view = ResolvedView(
        SimpleNamespace(
            _model_config=SimpleNamespace(
                hf_config=hf,
                num_attention_heads=num_attention_heads,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
            ),
            kv_cache_dtype=kv_cache_dtype,
            tp_size=tp_size,
            attn_dp_size=1,
            enable_deterministic_inference=deterministic,
            enable_hisparse=False,
            dsa_prefill_backend=dsa_prefill_backend,
            dsa_decode_backend=dsa_decode_backend,
        )
    )
    with (
        override_platform(is_npu=False, is_xpu=False, is_hip=is_hip),
        patch("torch.cuda.get_device_capability", return_value=sm),
        patch("torch.cuda.get_device_name", return_value=device_name),
    ):
        declared = _dsa_split_backend_resolution(view)
    return (
        declared.get("dsa_prefill_backend", dsa_prefill_backend),
        declared.get("dsa_decode_backend", dsa_decode_backend),
    )


class TestLearnableSinkBackendResolution(CustomTestCase):
    def test_defaults_to_triton_only_for_small_head_hy4_flash_on_h20(self):
        cases = (
            # H20 family + Hy4-Flash + TP=2/4/8 -> Triton explicit backends.
            (HY4F, "NVIDIA H20-3e", (9, 0), 4, False, "triton_sparse_mla", "triton"),
            (HY4F, "NVIDIA H20", (9, 0), 4, False, "triton_sparse_mla", "triton"),
            (HY4F, "NVIDIA H20 96GB", (9, 0), 8, False, "triton_sparse_mla", "triton"),
            (HY4F, "NVIDIA H20-3e", (9, 0), 2, False, "triton_sparse_mla", "triton"),
            # TP=1 leaves 64 SWA heads (no FlashMLA head padding) -> FlashMLA.
            (
                HY4F,
                "NVIDIA H20-3e",
                (9, 0),
                1,
                False,
                "flashmla_sparse",
                "flashmla_sparse",
            ),
            # Deterministic mode keeps FlashMLA's batch-invariant path.
            (
                HY4F,
                "NVIDIA H20-3e",
                (9, 0),
                4,
                True,
                "flashmla_sparse",
                "flashmla_sparse",
            ),
            # SKU boundary: H200, H100, and Blackwell keep FlashMLA default.
            (
                HY4F,
                "NVIDIA H200",
                (9, 0),
                4,
                False,
                "flashmla_sparse",
                "flashmla_sparse",
            ),
            (
                HY4F,
                "NVIDIA H100 80GB HBM3",
                (9, 0),
                4,
                False,
                "flashmla_sparse",
                "flashmla_sparse",
            ),
            (
                HY4F,
                "NVIDIA B200",
                (10, 0),
                4,
                False,
                "flashmla_sparse",
                "flashmla_sparse",
            ),
            # Other learnable-sink models stay on FlashMLA by default.
            (
                "HYV4ForCausalLM",
                "NVIDIA H20-3e",
                (9, 0),
                4,
                False,
                "flashmla_sparse",
                "flashmla_sparse",
            ),
        )
        for arch, name, sm, tp, det, exp_p, exp_d in cases:
            with self.subTest(arch=arch, name=name, sm=sm, tp=tp, det=det):
                got = _resolve_sink(
                    arch=arch,
                    device_name=name,
                    sm=sm,
                    tp_size=tp,
                    deterministic=det,
                )
                self.assertEqual(got, (exp_p, exp_d))

    def test_explicit_user_overrides_are_respected(self):
        # Users on H20 can force FlashMLA without any env var.
        self.assertEqual(
            _resolve_sink(
                dsa_prefill_backend="flashmla_sparse",
                dsa_decode_backend="flashmla_sparse",
            ),
            ("flashmla_sparse", "flashmla_sparse"),
        )
        # Mixed override: only decode pinned to FlashMLA, prefill stays Triton.
        self.assertEqual(
            _resolve_sink(dsa_decode_backend="flashmla_sparse"),
            ("triton_sparse_mla", "flashmla_sparse"),
        )
        # Users on non-H20 CUDA GPUs can opt into Triton explicitly.
        self.assertEqual(
            _resolve_sink(
                device_name="NVIDIA H200",
                dsa_prefill_backend="triton_sparse_mla",
                dsa_decode_backend="triton",
            ),
            ("triton_sparse_mla", "triton"),
        )

    def test_rejects_unsupported_sink_backends(self):
        for kwargs in (
            dict(dsa_prefill_backend="triton"),
            dict(dsa_prefill_backend="fa3"),
            dict(dsa_decode_backend="triton_sparse_mla"),
            dict(dsa_decode_backend="trtllm"),
            dict(is_hip=True, dsa_decode_backend="triton"),
            dict(is_hip=True, dsa_prefill_backend="triton_sparse_mla"),
        ):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    _resolve_sink(**kwargs)


class TestTritonBackendValidationAndPolicy(CustomTestCase):
    def test_validate_triton_decode_backend_guards(self):
        _validate_triton_decode_backend(
            kv_cache_dtype=torch.bfloat16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_kpool=1,
        )
        for bad in (
            dict(kv_cache_dtype=torch.float8_e4m3fn),
            dict(kv_lora_rank=192),
            dict(qk_rope_head_dim=0),
            dict(qk_rope_head_dim=48),
            dict(index_kpool=4),
        ):
            params = dict(
                kv_cache_dtype=torch.bfloat16,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                index_kpool=1,
            )
            params.update(bad)
            with self.subTest(**bad):
                with self.assertRaises(ValueError):
                    _validate_triton_decode_backend(**params)

    def test_h20_prefill_union_fills_16_row_tile_only(self):
        # H < 16 packs G = 16 // H tokens; H >= 16 already fills the MMA tile.
        cases = (
            (4, 2048, 8192, 4),
            (8, 2048, 8192, 2),
            (8, 512, 8192, 2),
            (16, 512, 8192, 0),
            (16, 2048, 8192, 0),
            (32, 512, 8192, 0),
            (8, 2176, 8192, 0),
            (8, 2048, 32, 0),
            (8, 0, 8192, 0),
        )
        for heads, width, tokens, expected in cases:
            with self.subTest(heads=heads, width=width, tokens=tokens):
                self.assertEqual(_h20_prefill_union(heads, width, tokens), expected)

    def test_h20_decode_kv_splits(self):
        # Tiny batches (base_ctas <= 4) may use up to 32 splits; medium batches
        # cap at 16; H=32 accounts for 2 head blocks per row (BLOCK_H=16).
        self.assertEqual(_h20_decode_kv_splits(1, 8, 2048, 78, 64), 32)
        self.assertEqual(_h20_decode_kv_splits(6, 8, 2048, 78, 64), 16)
        self.assertEqual(_h20_decode_kv_splits(40, 16, 2048, 78, 64), 2)
        self.assertEqual(_h20_decode_kv_splits(40, 32, 2048, 78, 64), 1)
        self.assertEqual(_h20_decode_kv_splits(192, 8, 2048, 78, 64), 1)
        self.assertEqual(_h20_decode_kv_splits(0, 8, 2048, 78, 64), 1)


if __name__ == "__main__":
    unittest.main()
