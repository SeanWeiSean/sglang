# SPDX-License-Identifier: Apache-2.0
"""Learnable attention sinks in the Triton split-K sparse-MLA decode, and the
H20 Hy4-flash route that drives it and the sink prefill, against an fp32
reference."""

import unittest

import torch

from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
    triton_sparse_mla_decode_splitk,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

D_QK, D_V, SM_SCALE = 576, 512, 0.0625


def _reference(q, kv, indices, attn_sink):
    """Each token attends over its own valid selected rows, with a zero-value
    per-head sink logit in the softmax denominator."""
    T, h, _ = q.shape
    out = torch.zeros(T, h, D_V, dtype=torch.float32, device=q.device)
    qf, kf = q.float(), kv.float()
    for t in range(T):
        idx = indices[t]
        idx = idx[idx >= 0]
        if idx.numel() == 0:
            continue
        k = kf[idx]
        scores = torch.cat([(qf[t] @ k.T) * SM_SCALE, attn_sink[:, None]], dim=-1)
        out[t] = torch.softmax(scores, dim=-1)[:, : k.shape[0]] @ k[:, :D_V]
    return out.to(torch.bfloat16)


def _inputs(T, S, h, topk, seed, valid_frac=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(T, h, D_QK, dtype=torch.bfloat16, device="cuda", generator=g)
    kv = torch.randn(S, D_QK, dtype=torch.bfloat16, device="cuda", generator=g)
    idx = torch.full((T, topk), -1, dtype=torch.int32, device="cuda")
    n = max(1, int(topk * valid_frac))
    for t in range(T):
        idx[t, :n] = torch.randperm(S, device="cuda", generator=g)[:n].to(torch.int32)
    sink = torch.randn(h, dtype=torch.float32, device="cuda", generator=g) * 4.0
    return q, kv, idx, sink


def _assert_matches(case, out, ref, tag):
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    mabs = (out.float() - ref.float()).abs().max().item()
    case.assertGreater(cos, 0.999, f"{tag}: cosine {cos:.6f}")
    case.assertLess(mabs, 0.05, f"{tag}: max_abs {mabs:.4f}")


def _decode(q, kv, idx, sink, **kw):
    return triton_sparse_mla_decode_splitk(
        q_nope=q[..., :D_V],
        q_rope=q[..., D_V:],
        kv=kv.unsqueeze(1),
        indices=idx.unsqueeze(1),
        sm_scale=SM_SCALE,
        d_v=D_V,
        attn_sink=sink,
        **kw,
    ).squeeze(0)


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestTritonSparseMLADecodeSink(CustomTestCase):
    def test_single_pass_and_split_reduce(self):
        # kv_splits=1 runs the fused single-pass kernel; more splits run the
        # split + reduce pair. Both must fold the sink into the denominator.
        for h, topk, bs, kv_splits in (
            (8, 2048, 6, 1),
            (8, 2048, 6, 16),
            (16, 512, 24, 1),
            (16, 512, 24, 4),
        ):
            with self.subTest(h=h, topk=topk, bs=bs, kv_splits=kv_splits):
                q, kv, idx, sink = _inputs(bs, topk * 2, h, topk, seed=bs + h)
                lengths = (idx >= 0).sum(dim=-1).to(torch.int32)
                _assert_matches(
                    self,
                    _decode(q, kv, idx, sink, kv_splits=kv_splits, lengths=lengths),
                    _reference(q, kv, idx, sink),
                    f"h={h} bs={bs} splits={kv_splits}",
                )

    def test_stale_tail_past_lengths_is_ignored(self):
        # Only the stale slots contribute nonzero values.
        h, topk, bs, keep = 8, 1024, 6, 515
        q = torch.zeros(bs, h, D_QK, dtype=torch.bfloat16, device="cuda")
        kv = torch.zeros(topk, D_QK, dtype=q.dtype, device=q.device)
        kv[keep:, :D_V] = 1
        idx = torch.arange(topk, dtype=torch.int32, device=q.device).repeat(bs, 1)
        lengths = torch.full((bs,), keep, dtype=torch.int32, device="cuda")
        sink = torch.zeros(h, dtype=torch.float32, device=q.device)
        for kv_splits in (1, 4):
            with self.subTest(kv_splits=kv_splits):
                out = _decode(
                    q,
                    kv,
                    idx,
                    sink,
                    kv_splits=kv_splits,
                    lengths=lengths,
                    lengths_tail_invalid=False,
                )
                torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)

    def test_empty_rows_stay_zero_with_sink(self):
        # Both fused (kv_splits=1) and split-K reduce must return exact zeros
        # without NaNs for lengths=0 (0 tiles) and all -1 slots (nonzero tiles).
        h, topk, bs = 8, 1024, 4
        q, kv, idx, sink = _inputs(bs, topk * 2, h, topk, seed=42, valid_frac=0.5)
        lengths = (idx >= 0).sum(dim=-1).to(torch.int32)
        lengths[0] = 0
        idx[1] = -1
        visible = idx.clone()
        visible[0] = -1
        ref = _reference(q, kv, visible, sink)
        for kv_splits in (1, 4):
            with self.subTest(kv_splits=kv_splits):
                out = _decode(
                    q,
                    kv,
                    idx,
                    sink,
                    kv_splits=kv_splits,
                    lengths=lengths,
                    lengths_tail_invalid=False,
                )
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(out[0].abs().max().item(), 0.0)
                self.assertEqual(out[1].abs().max().item(), 0.0)
                _assert_matches(self, out[2:], ref[2:], f"empty-mix splits={kv_splits}")


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestH20SinkRoute(CustomTestCase):
    """`_forward_h20_sink_small_heads` across Hy4-flash TP shapes: decode and
    verify batches take split-K, larger batches take the union prefill."""

    def _backend(self):
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        backend.dsa_index_topk = 2048
        backend.dsa_triton_union = 0
        backend._triton_sparse_mla_workspaces = {}
        backend._h20_num_sms = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        return backend

    def test_matches_reference(self):
        backend = self._backend()
        for h, width, T in (
            (4, 2048, 6),  # TP=8 DSA verify
            (8, 2048, 6),  # TP=4 DSA verify
            (8, 2176, 6),  # TP=4 DFly draft
            (16, 512, 48),  # TP=4 sliding-window verify
            (32, 512, 6),  # TP=2 sliding-window verify (2 head blocks)
            (4, 2048, 1025),  # TP=8 DSA prefill, union 4 with a tail row
            (8, 2048, 1027),  # TP=4 DSA prefill, union 2 with a tail row
            (16, 512, 2050),  # TP=4 sliding-window prefill, union 4 (64 rows)
        ):
            with self.subTest(h=h, width=width, T=T):
                q, kv, idx, sink = _inputs(
                    T, width * 2, h, width, seed=T, valid_frac=0.8
                )
                out = backend._forward_h20_sink_small_heads(
                    q_all=q,
                    kv_cache=kv,
                    v_head_dim=D_V,
                    page_table_1=idx,
                    sm_scale=SM_SCALE,
                    topk_length=(idx >= 0).sum(dim=-1).to(torch.int32),
                    attn_sink=sink,
                )
                self.assertEqual(tuple(out.shape), (T, h, D_V))
                self.assertEqual(out.dtype, torch.bfloat16)
                _assert_matches(self, out, _reference(q, kv, idx, sink), f"h={h} T={T}")


if __name__ == "__main__":
    unittest.main()
