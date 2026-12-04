"""Automated tests verifying manifest integrity, deterministic recomputation, and raw invariants."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_diagnostics  # noqa: E402


class TestRecomputation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fresh = run_diagnostics.build_report(REPO_ROOT)
        cls.on_disk = json.loads(
            (REPO_ROOT / "results" / "diagnostics_report.json").read_text(encoding="utf-8")
        )

    def test_manifest_and_inventory_integrity(self) -> None:
        inv = self.fresh["inventory"]
        self.assertEqual(inv["checksum_mismatches"], [])
        self.assertEqual(inv["forbidden_key_violations"], [])
        self.assertEqual(inv["n_run_files"], 25)
        self.assertEqual(inv["n_control_files"], 10)
        self.assertEqual(inv["n_ground_truth_files"], 5)
        self.assertEqual(inv["executed_generations"], 7561)
        self.assertEqual(inv["skipped_zero_token_turns"], 49)
        self.assertEqual(inv["scheduled_slots"], 7610)

    def test_deterministic_match_with_disk_report(self) -> None:
        self.assertEqual(self.fresh, self.on_disk)

    def test_calibration_and_fallback_invariants(self) -> None:
        cal = self.fresh["calibration"]
        self.assertEqual(cal["n_tahoe_runs_audited"], 5430)
        cd274 = cal["mean_delta_global_fallback"]["CD274"]
        b2m = cal["mean_delta_global_fallback"]["B2M"]
        self.assertEqual(cd274["exact_mdg_0p00119_count"], 5143)
        self.assertAlmostEqual(cd274["exact_mdg_0p00119_pct"], 94.71, places=2)
        self.assertEqual(cd274["total_inert_count"], 5233)
        self.assertAlmostEqual(cd274["total_inert_pct"], 96.37, places=2)
        self.assertEqual(b2m["exact_mdg_0p05768_count"], 1328)
        self.assertAlmostEqual(b2m["exact_mdg_0p05768_pct"], 24.46, places=2)

        # Across-drug ranking collapse on A549 pooled PB20 (n=16)
        a549_p = cal["across_perturbation_ranking"]["A549_pooled_PB20"]
        self.assertEqual(a549_p["n_drugs"], 16)
        self.assertLess(a549_p["b2m_pearson"]["r"], 0.0)
        self.assertIn("fine-tuning corpus", cal["corpus_overlap_note"])

    def test_decoding_and_r13_scoped_dedup_invariants(self) -> None:
        dec = self.fresh["decoding"]
        sb = dec["silent_truncation_bug_highlights"]
        self.assertEqual(sb["R03_ge_3000_tok_count"], 309)
        self.assertEqual(sb["R03_logged_truncated_count"], 0)

        r12 = dec["r12_8192tok_bimodal_audit"]
        self.assertEqual(r12["clean_completions_count"], 50)
        self.assertEqual(r12["ceiling_hits_count"], 190)

        r13 = dec["r13_decoding_and_dedup_ablation"]
        self.assertEqual(r13["exact_1024_1024_alternating_loop_count"], 272)
        scope = r13["dedup_accuracy_scope"]
        self.assertEqual(scope["n_drugs"], 1)
        self.assertEqual(scope["n_lines"], 1)
        self.assertEqual(scope["n_genes"], 11)
        self.assertEqual(scope["regimes_improved"], 4)
        self.assertEqual(scope["regimes_tested"], 5)

    def test_k562_and_ood_invariants(self) -> None:
        dp = self.fresh["decoder_priors"]
        self.assertEqual(dp["r1_to_r6_512tok_truncation"]["truncated"], 239)
        self.assertEqual(dp["r1_to_r6_512tok_truncation"]["total"], 240)
        self.assertEqual(dp["r7_1536tok_truncation"]["truncated"], 33)
        disc = dp["r7_prior_report_discrepancy_check"]
        self.assertEqual(disc["DDIT4_count"], 26)
        self.assertEqual(disc["CEBPB_count"], 2)
        self.assertEqual(disc["ATF5_count"], 2)

        dong = self.fresh["ood_composition"]["dong_cross_decoder_ood_screen"]
        self.assertEqual(dong["n_stimulated_arms"], 9)
        self.assertEqual(dong["dEff_nominal_p_lt_0p05_count"], 4)
        self.assertEqual(dong["dEff_bh_q_lt_0p05_count"], 0)
        self.assertEqual(dong["dExh_bh_q_lt_0p05_count"], 0)
        self.assertEqual(dong["dPDCD1_bh_q_lt_0p05_count"], 0)
        self.assertEqual(dong["dGZMB_bh_q_lt_0p05_count"], 0)
        for arm in dong["stimulated_arms"]:
            self.assertIn("dEff_p_raw", arm)
            self.assertIn("dEff_q_bh", arm)

    def test_input_ood_and_pseudoreplication_invariants(self) -> None:
        io = self.fresh["input_ood"]
        self.assertEqual(io["n_matched_arms"], 14)
        self.assertAlmostEqual(io["ifng_inflation_min"], 2.11, places=2)
        self.assertAlmostEqual(io["ifng_inflation_max"], 8.38, places=2)

        cp = self.fresh["design_hygiene"]["control_pseudoreplication"]
        self.assertEqual(cp["n_cohorts"], 10)
        self.assertGreater(cp["tahoe_pairwise_r_range"][0], 0.75)
        self.assertGreater(cp["dong_pairwise_r_range"][0], 0.88)


if __name__ == "__main__":
    unittest.main()
