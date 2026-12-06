"""Automated tests verifying stats primitives, manifest integrity, deterministic recomputation, and invariants."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from cellgemma_diagnostics import stats  # noqa: E402
import run_diagnostics  # noqa: E402


class TestStatsPrimitives(unittest.TestCase):
    def test_student_t_known_critical_values(self) -> None:
        # Exact analytical / standard two-sided Student-t p-values
        self.assertAlmostEqual(stats.student_t_two_sided_p(0.0, 10), 1.0, places=10)
        # df=1 (Cauchy): t=1.0 -> exact two-sided p = 0.5
        self.assertAlmostEqual(stats.student_t_two_sided_p(1.0, 1), 0.5, places=10)
        # df=9: t=2.262157 -> p = 0.05
        self.assertAlmostEqual(stats.student_t_two_sided_p(2.26215716, 9), 0.05, places=6)
        # df=4: t=2.776445 -> p = 0.05
        self.assertAlmostEqual(stats.student_t_two_sided_p(2.77644511, 4), 0.05, places=6)

    def test_paired_t_test(self) -> None:
        a = [10.0, 12.0, 14.0, 16.0, 18.0]
        b = [9.0, 10.0, 13.0, 14.0, 15.0]
        # diffs = [1, 2, 1, 2, 3], mean=1.8, sd=sqrt(0.7)=0.83666, t=1.8/(0.83666/sqrt(5))=4.8107
        res = stats.paired_t_test(a, b)
        self.assertEqual(res["n"], 5)
        self.assertEqual(res["df"], 4)
        self.assertAlmostEqual(res["mean_diff"], 1.8, places=6)
        self.assertAlmostEqual(res["t"], 4.810702, places=4)
        self.assertAlmostEqual(res["p"], 0.008581, places=4)

    def test_pearson_and_spearman(self) -> None:
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        pr = stats.pearson_r(x, y)
        self.assertAlmostEqual(pr["r"], 1.0, places=10)
        self.assertAlmostEqual(pr["p"], 0.0, places=10)

        # Tied ranks check
        xt = [1.0, 2.0, 2.0, 4.0]
        yt = [10.0, 20.0, 20.0, 40.0]
        sp = stats.spearman_rho(xt, yt)
        self.assertAlmostEqual(sp["rho"], 1.0, places=10)

    def test_bh_fdr(self) -> None:
        ps = [0.005, 0.02, 0.04, 0.50]
        qs = stats.bh_fdr(ps)
        expected = [0.02, 0.04, 0.05333333, 0.50]
        for q, exp in zip(qs, expected):
            self.assertAlmostEqual(q, exp, places=6)


class TestRecomputation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fresh = run_diagnostics.build_report(REPO_ROOT)
        cls.on_disk_text = (REPO_ROOT / "results" / "diagnostics_report.json").read_text(encoding="utf-8")
        cls.on_disk = json.loads(cls.on_disk_text)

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
        self.assertNotIn("~20x-37x", self.on_disk_text)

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

        a549_p = cal["across_perturbation_ranking"]["A549_pooled_PB20"]
        self.assertEqual(a549_p["n_drugs"], 16)
        self.assertLess(a549_p["b2m_pearson"]["r"], 0.0)
        self.assertIn("fine-tuning corpus", cal["corpus_overlap_note"])
        self.assertIn("23.18x", cal["unit_scale_mismatch"]["note"])

    def test_decoding_dynamic_caps_and_profile_level_df(self) -> None:
        dec = self.fresh["decoding"]
        by_round = {r["round"]: r for r in dec["per_round_token_audit"]}
        # Assert R01 and R02 caps are derived dynamically (not hardcoded to 4096)
        self.assertEqual(by_round["R01_stage_a"]["max_new_tokens_cap"], 512)
        self.assertEqual(by_round["R01_stage_b"]["max_new_tokens_cap"], 1024)
        self.assertEqual(by_round["R02_2048"]["max_new_tokens_cap"], 2048)
        self.assertEqual(by_round["R02_4096"]["max_new_tokens_cap"], 4096)
        self.assertEqual(by_round["R02_4096"]["not_truncated_ge_3900_count"], 41)
        self.assertEqual(by_round["R03"]["not_truncated_ge_3900_count"], 129)

        sb = dec["silent_truncation_bug_highlights"]
        self.assertEqual(sb["R03_ge_3000_tok_count"], 309)
        self.assertEqual(sb["R03_logged_truncated_count"], 0)

        r12 = dec["r12_8192tok_bimodal_audit"]
        self.assertEqual(r12["clean_completions_count"], 50)
        self.assertEqual(r12["ceiling_hits_count"], 190)
        # Assert profile-level df == 9 (no seed pseudoreplication) on every R10 vs R12 paired comparison
        for arm in r12["r10_vs_r12_paired_arms"]:
            self.assertEqual(arm["df"], 9)
            self.assertEqual(arm["n_profiles"], 10)
            self.assertEqual(arm["n_obs"], 30)
        ht29_combo = next(
            a for a in r12["r10_vs_r12_paired_arms"]
            if a["cell_line"] == "HT29" and a["label"] == "Combo_Binimetinib+IFNG"
        )
        self.assertAlmostEqual(ht29_combo["probe_score_p"], 0.001473, places=5)

        r13 = dec["r13_decoding_and_dedup_ablation"]
        self.assertEqual(r13["exact_1024_1024_all_regimes_count"], 272)
        self.assertEqual(r13["rp_1_exact_1024_1024_count"], 50)
        self.assertEqual(r13["rp_1_total"], 80)
        self.assertAlmostEqual(r13["rp_1_exact_1024_1024_pct"], 62.5, places=1)
        self.assertEqual(r13["rp_gt_1_exact_1024_1024_count"], 222)
        self.assertEqual(r13["rp_gt_1_total"], 280)
        self.assertAlmostEqual(r13["rp_gt_1_exact_1024_1024_pct"], 79.3, places=1)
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
        self.assertTrue(dp["r03_r04_egfr_dkd_identical_repeat"])

        # Assert deduplicated 4 pairs and cell-level df == 4 (no seed pseudoreplication)
        pairs = dp["length_feature_confound_512_vs_1536"]
        self.assertEqual(len(pairs), 4)
        for p in pairs:
            self.assertEqual(p["df"], 4)
            self.assertEqual(p["n_cells"], 5)
            self.assertEqual(p["n_obs"], 10)
        socs1 = next(p for p in pairs if p["label"] == "PTPN2_SOCS1_DKD")
        self.assertGreater(socs1["WARS1_paired_p"], 0.05)

        counts = dp["r7_key_gene_counts"]
        self.assertEqual(counts["DDIT4_count"], 26)
        self.assertEqual(counts["IGFBP2_count"], 18)
        self.assertEqual(counts["SLC3A2_count"], 18)
        self.assertEqual(counts["CCPG1_count"], 17)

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
            self.assertIn("mean_eff_exh_ratio", arm)
            self.assertIn("ratio_of_means_eff_to_exh", arm)

        ro = self.fresh["ood_composition"]["rollout_structural_audit"]
        self.assertEqual(ro["total_tumor_executed_turns"], 671)
        self.assertEqual(ro["cd274_gate_fires_executed_count"], 13)
        v4 = next(v for v in ro["by_version"] if v["version"] == "v4_pb20")
        self.assertAlmostEqual(v4["tumor_trunc_pct_of_executed"], 68.26, places=2)
        self.assertAlmostEqual(v4["tumor_trunc_pct_of_scheduled"], 63.33, places=2)
        self.assertAlmostEqual(v4["cd274_gate_ge_0p05_pct_of_executed"], 3.59, places=2)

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
