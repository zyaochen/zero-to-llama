#!/usr/bin/env python3
"""Unit tests for LCPP-24 offline CPU simulator (python3 test_local_mcp.py)."""

from __future__ import annotations

import io
import os
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sim_local_mcp as sim


class TestLocalMcpSimulator(unittest.TestCase):
    def test_bidirectional_encoders_allocate_zero_kv(self) -> None:
        self.assertEqual(sim.kv_bytes_per_token(sim.MODELS["bge-m3"], "f16"), 0.0)
        self.assertEqual(
            sim.kv_bytes_per_token(sim.MODELS["bge-reranker-v2-m3"], "q8_0"), 0.0
        )

    def test_causal_chat_kv_bytes_match_gqa_formula(self) -> None:
        # Qwen3-8B: 36L * 2(K,V) * 8 KV heads * 128 head_dim * 2B = 144 KiB/tok
        self.assertAlmostEqual(
            sim.kv_bytes_per_token(sim.MODELS["Qwen3-8B"], "f16"),
            144.0 * 1024.0,
        )
        # Qwen3-14B: 40L -> 160 KiB/tok F16, 85 KiB/tok Q8_0, 45 KiB/tok Q4_0
        self.assertAlmostEqual(
            sim.kv_bytes_per_token(sim.MODELS["Qwen3-14B"], "f16"),
            160.0 * 1024.0,
        )
        self.assertAlmostEqual(
            sim.kv_bytes_per_token(sim.MODELS["Qwen3-14B"], "q8_0"),
            85.0 * 1024.0,
        )
        self.assertAlmostEqual(
            sim.kv_bytes_per_token(sim.MODELS["Qwen3-14B"], "q4_0"),
            45.0 * 1024.0,
        )

    def test_causal_retrieval_models_keep_scratch_kv_only_for_ubatch(self) -> None:
        bi = sim.retrieval_worker_gib(sim.MODELS["bge-m3"], "Q8_0", ubatch=2048)
        ca = sim.retrieval_worker_gib(
            sim.MODELS["Qwen3-Embedding-0.6B"], "Q8_0", ubatch=2048
        )
        self.assertEqual(bi["scratch_kv_gib"], 0.0)
        self.assertGreater(ca["scratch_kv_gib"], 0.0)
        # 28L * 2 * 8 * 128 * 2B = 112 KiB/tok * 2048 = 224 MiB = 0.21875 GiB
        self.assertAlmostEqual(ca["scratch_kv_gib"], 224.0 / 1024.0, places=5)

    def test_compute_buffer_scales_quadratically_without_flash_attn(self) -> None:
        m = sim.MODELS["bge-reranker-v2-m3"]
        fa_off_512 = sim.compute_buffer_mib(m, 512, flash_attn=False)
        fa_off_4096 = sim.compute_buffer_mib(m, 4096, flash_attn=False)
        fa_on_4096 = sim.compute_buffer_mib(m, 4096, flash_attn=True)
        # At ubatch=4096 without FA, attention matrix alone adds 1024 MiB
        self.assertGreater(fa_off_4096 - fa_on_4096, 950.0)
        self.assertGreater(fa_off_4096, fa_off_512 * 10.0)

    def test_router_overhead_exceeds_3proc_by_master_only(self) -> None:
        r_3proc = sim.runtime_overhead_gib("3proc", "cuda")
        r_router = sim.runtime_overhead_gib("router_all_resident", "cuda")
        r_lru = sim.runtime_overhead_gib("router_lru_2", "cuda")
        self.assertAlmostEqual(r_router - r_3proc, 0.04, places=5)
        self.assertLess(r_lru, r_3proc)

    def test_16g_q8_vs_q4_retrieval_keeps_identical_slot_count(self) -> None:
        q8 = sim.plan_colocation(
            label="q8",
            usable_gib=14.5,
            backend="metal",
            topology="3proc",
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            ctx_per_slot=16384,
        )
        q4 = sim.plan_colocation(
            label="q4",
            usable_gib=14.5,
            backend="metal",
            topology="3proc",
            emb_model="bge-m3",
            emb_quant="Q4_K_M",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q4_K_M",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            ctx_per_slot=16384,
        )
        self.assertEqual(q8["max_chat_slots"], q4["max_chat_slots"])
        self.assertEqual(q8["max_chat_slots"], 6)
        self.assertAlmostEqual(
            float(q4["remaining_kv_gib"]) - float(q8["remaining_kv_gib"]),
            0.38,
            places=2,
        )

    def test_24g_32b_colocation_exceeds_16k_slot_budget(self) -> None:
        r = sim.plan_colocation(
            label="24g-32b",
            usable_gib=22.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-32B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=16384,
        )
        self.assertFalse(r["fits_one_slot"])
        self.assertEqual(r["max_chat_slots"], 0)
        self.assertEqual(r["max_single_ctx"], 8192)

    def test_32g_q8_kv_gives_more_slots_than_f16_kv(self) -> None:
        r_q8 = sim.plan_colocation(
            label="32g-q8",
            usable_gib=30.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="bge-m3",
            emb_quant="F16",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="F16",
            chat_model="Qwen3-32B",
            chat_quant="Q4_K_M",
            chat_kv_type="q8_0",
            ctx_per_slot=16384,
        )
        r_f16 = sim.plan_colocation(
            label="32g-f16",
            usable_gib=30.5,
            backend="cuda",
            topology="router_all_resident",
            emb_model="bge-m3",
            emb_quant="F16",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="F16",
            chat_model="Qwen3-32B",
            chat_quant="Q4_K_M",
            chat_kv_type="f16",
            ctx_per_slot=16384,
        )
        self.assertEqual(r_q8["max_chat_slots"], 3)
        self.assertEqual(r_f16["max_chat_slots"], 2)
        self.assertGreater(int(r_q8["max_single_ctx"]), int(r_f16["max_single_ctx"]))

    def test_ubatch_below_doc_length_flags_truncation(self) -> None:
        rows = sim.simulate_ubatch_sweep(
            "bge-reranker-v2-m3",
            "Q8_0",
            sim.HARDWARE_PROFILES["24g_gpu"],
            num_docs=20,
            tokens_per_doc=448,
            ubatches=(256, 512, 2048),
        )
        self.assertTrue(rows[0]["truncated"])
        self.assertFalse(rows[1]["truncated"])
        self.assertFalse(rows[2]["truncated"])

    def test_larger_ubatch_raises_throughput_and_hol_wait(self) -> None:
        rows = sim.simulate_ubatch_sweep(
            "bge-reranker-v2-m3",
            "Q8_0",
            sim.HARDWARE_PROFILES["24g_gpu"],
            num_docs=20,
            tokens_per_doc=448,
            ubatches=(512, 1024, 2048, 4096),
        )
        tps = [float(r["tok_per_s"]) for r in rows]
        hol = [float(r["hol_p99_ms"]) for r in rows]
        self.assertEqual(tps, sorted(tps))
        self.assertEqual(hol, sorted(hol))
        self.assertGreater(hol[-1], hol[0] * 5.0)

    def test_cpu_oversized_ubatch_gives_minimal_gain_but_multi_second_hol(self) -> None:
        rows = sim.simulate_ubatch_sweep(
            "bge-reranker-v2-m3",
            "Q8_0",
            sim.HARDWARE_PROFILES["16g_cpu"],
            num_docs=20,
            tokens_per_doc=448,
            ubatches=(512, 4096),
        )
        gain_ratio = float(rows[1]["tok_per_s"]) / float(rows[0]["tok_per_s"])
        self.assertLess(gain_ratio, 1.05)
        self.assertGreater(float(rows[1]["hol_p99_ms"]), 3500.0)

    def test_mcp_schema_tokens_scale_linearly_and_verbose_exceeds_compact(self) -> None:
        r0 = sim.estimate_mcp_overhead(0)
        r10_c = sim.estimate_mcp_overhead(10, verbose_schema=False)
        r20_c = sim.estimate_mcp_overhead(20, verbose_schema=False)
        r20_v = sim.estimate_mcp_overhead(20, verbose_schema=True)
        self.assertEqual(r0["schema_tokens"], 0.0)
        self.assertGreater(r20_c["schema_tokens"], r10_c["schema_tokens"])
        self.assertGreater(r20_v["schema_tokens"], r20_c["schema_tokens"])
        # 40 verbose tools should exceed 50% of a 16k window
        r40_v = sim.estimate_mcp_overhead(40, verbose_schema=True, ctx_size=16384)
        self.assertGreater(r40_v["ctx_share_pct"], 50.0)

    def test_prefix_cache_slashes_mcp_ttft(self) -> None:
        r = sim.estimate_mcp_overhead(20, verbose_schema=True, prefill_tps=2400.0)
        self.assertGreater(r["cold_ttft_ms"], r["cached_ttft_ms"] * 5.0)

    def test_e2e_prefix_cache_miss_flips_bottleneck_to_prefill(self) -> None:
        hw = sim.HARDWARE_PROFILES["24g_gpu"]
        hit = sim.simulate_e2e_pipeline(
            label="hit",
            hw=hw,
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            prefix_cache=True,
        )
        miss = sim.simulate_e2e_pipeline(
            label="miss",
            hw=hw,
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            prefix_cache=False,
        )
        self.assertEqual(hit["bottleneck"], "LLM Decode")
        self.assertEqual(miss["bottleneck"], "LLM Prefill")
        self.assertGreater(float(miss["prefill_ms"]), float(hit["prefill_ms"]) * 5.0)

    def test_e2e_router_lru_swap_adds_multi_second_penalty(self) -> None:
        hw = sim.HARDWARE_PROFILES["24g_gpu"]
        resident = sim.simulate_e2e_pipeline(
            label="res",
            hw=hw,
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            lru_swaps=0,
        )
        swapped = sim.simulate_e2e_pipeline(
            label="lru",
            hw=hw,
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-14B",
            chat_quant="Q4_K_M",
            lru_swaps=2,
        )
        self.assertEqual(resident["lru_swap_ms"], 0.0)
        self.assertGreater(float(swapped["lru_swap_ms"]), 3000.0)
        self.assertGreater(float(swapped["total_ms"]), float(resident["total_ms"]) + 3000.0)

    def test_e2e_cpu_thread_contention_degrades_latency_proportionally(self) -> None:
        hw = sim.HARDWARE_PROFILES["16g_cpu"]
        pinned = sim.simulate_e2e_pipeline(
            label="pinned",
            hw=hw,
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            contention_factor=1.0,
        )
        contended = sim.simulate_e2e_pipeline(
            label="contended",
            hw=hw,
            emb_model="bge-m3",
            emb_quant="Q8_0",
            rerank_model="bge-reranker-v2-m3",
            rerank_quant="Q8_0",
            chat_model="Qwen3-8B",
            chat_quant="Q4_K_M",
            contention_factor=2.2,
        )
        self.assertGreater(float(contended["total_ms"]), float(pinned["total_ms"]) * 2.1)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            sim.kv_bytes_per_token(sim.MODELS["Qwen3-8B"], "fp8")
        with self.assertRaises(ValueError):
            sim.compute_buffer_mib(sim.MODELS["bge-m3"], 0)
        with self.assertRaises(ValueError):
            sim.runtime_overhead_gib("unknown", "cuda")
        with self.assertRaises(ValueError):
            sim.estimate_mcp_overhead(-1)

    def test_cli_runs_all_scenarios_cleanly(self) -> None:
        for sc in ("mem", "batch", "mcp", "e2e", "all"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = sim.main(["--scenario", sc])
            self.assertEqual(rc, 0)
            self.assertGreater(len(buf.getvalue().strip()), 80)


if __name__ == "__main__":
    unittest.main()
