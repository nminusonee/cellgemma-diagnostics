"""Automated zero-PII and binary PNG metadata hygiene test suite.

Never hardcodes any real personal name or OS username in test source;
delegates dynamic OS-identity detection to scripts/check_hygiene.py.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_hygiene  # noqa: E402


class TestZeroPII(unittest.TestCase):
    def test_zero_pii_across_entire_repo(self) -> None:
        violations = check_hygiene.check_zero_pii(REPO_ROOT)
        self.assertEqual(
            violations,
            [],
            msg="Zero-PII hygiene violations found:\n" + "\n".join(violations),
        )

    def test_all_six_figures_exist_and_have_zero_png_text_chunks(self) -> None:
        expected = [
            "fig1_calibration_and_ranking_collapse.png",
            "fig2_runaway_and_silent_truncation.png",
            "fig3_r13_sampling_and_dedup_ablation.png",
            "fig4_input_ood_and_pseudoreplication.png",
            "fig5_k562_decoder_length_and_priors.png",
            "fig6_ood_composition_and_rollouts.png",
        ]
        fig_dir = REPO_ROOT / "figures"
        for name in expected:
            p = fig_dir / name
            self.assertTrue(p.is_file(), f"Missing figure: {name}")
            chunks = check_hygiene.inspect_png_text_chunks(p)
            self.assertEqual(chunks, [], f"PNG metadata chunks found in {name}: {chunks}")

    def test_pseudonym_allowed_and_no_kaggle_metadata(self) -> None:
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("nminusonee", pyproject)
        kaggle_files = list(REPO_ROOT.rglob("kernel-metadata.json"))
        self.assertEqual(kaggle_files, [])


if __name__ == "__main__":
    unittest.main()
