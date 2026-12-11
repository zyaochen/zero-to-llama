#!/usr/bin/env python3
"""LCPP-23 回归测试：python3 test_plan.py"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'common'))
import hybrid_ledger as hl  # noqa: E402
import plan  # noqa: E402


class TestQwen4LlamaPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.man = hl.load_manifest()
        cls.g = hl.geometry(cls.man, plan.MODEL)

    def test_qsa_indexer_doubles_raw_and_pooled(self):
        self.assertEqual(hl.kv_per_token(self.g, 'f16'), 20 * hl.KiB)
        self.assertEqual(hl.indexer_per_token(self.g, 'f16'), 5 * hl.KiB)
        self.assertEqual(hl.kv_total_per_token(self.g, 'f16'), 25 * hl.KiB)
        self.assertAlmostEqual(hl.kv_total_per_token(self.g, 'q8_0'), 13600.0)
        self.assertAlmostEqual(hl.kv_total_per_token(self.g, 'q4_0'), 7200.0)

    def test_deltanet_recurrent_state_is_f32_constant(self):
        self.assertAlmostEqual(hl.rec_per_seq(self.g) / hl.MiB, 62.8125, places=4)
        self.assertEqual(hl.rec_total(self.g, 1, 3), 4 * hl.rec_per_seq(self.g))

    def test_unsloth_split_and_lazy_ple_bytes(self):
        w = hl.weight_bytes(self.man, plan.MODEL, 'unsloth', 'UD-Q4_K_M')
        p = hl.ple_bytes(self.man, plan.MODEL, 'unsloth', 'UD-Q4_K_M')
        self.assertEqual(w + p, 35_184_587_040)
        self.assertAlmostEqual(w / hl.GiB, 22.04, places=2)
        self.assertAlmostEqual(p / hl.GiB, 10.73, places=2)

    def test_ggml_org_artifacts_and_mtp_sidecars(self):
        self.assertEqual(hl.weight_bytes(self.man, plan.MODEL, 'ggml-org', 'Q4_K_M'), 32_897_838_496)
        self.assertEqual(hl.sidecar_bytes(self.man, plan.MODEL, 'ggml-org', 'mtp_q4_0'), 1_087_188_640)
        self.assertEqual(hl.sidecar_bytes(self.man, plan.MODEL, 'ggml-org', 'mtp_q8_0'), 2_006_806_176)

    def test_24g_cannot_fit_full_gpu_without_ot(self):
        r = plan.summarize_scenario(self.man, '24G', 24, 'UD-Q4_K_M', 'q4_0', 1, 0, False)
        self.assertFalse(r['fits_full_gpu'])
        self.assertEqual(r['max_ctx'], 0)

    def test_32g_fits_ud_q4_with_mtp_and_mmproj(self):
        r = plan.summarize_scenario(self.man, '32G', 32, 'UD-Q4_K_M', 'q8_0', 1, 3, True)
        self.assertTrue(r['fits_full_gpu'])
        self.assertEqual(r['max_ctx'], 462_592)
        self.assertAlmostEqual(r['fixed_gib'], 25.14, places=2)

    def test_32g_q4_kv_expands_context_to_873k(self):
        r = plan.summarize_scenario(self.man, '32G-q4', 32, 'UD-Q4_K_M', 'q4_0', 1, 3, True)
        self.assertEqual(r['max_ctx'], 873_984)

    def test_48g_and_96g_reach_full_1m_context(self):
        r48 = plan.summarize_scenario(self.man, '48G', 48, 'UD-Q6_K', 'q8_0', 1, 3, True)
        r96 = plan.summarize_scenario(self.man, '96G', 96, 'Q8_0', 'q8_0', 1, 3, True)
        self.assertEqual(r48['max_ctx'], 1_048_576)
        self.assertEqual(r96['max_ctx'], 1_048_576)

    def test_moe_tg_bound_refused(self):
        with self.assertRaises(ValueError):
            hl.tg_bound(23.66, 1792, self.g, ffn='moe')

    def test_cli_matrix_and_single(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(plan.main(['--matrix']), 0)
        out = buf.getvalue()
        self.assertIn('462,592', out)
        self.assertIn('1,048,576', out)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            self.assertEqual(plan.main(['--card', '32', '--quant', 'UD-Q4_K_M', '--mtp', '3', '--mmproj']), 0)
        self.assertIn('10.73 GiB', buf2.getvalue())


if __name__ == '__main__':
    unittest.main(verbosity=2)
