"""Automated scope-hygiene tests: block therapeutic/claim framing while allowing probe/dataset nouns."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_hygiene  # noqa: E402


class TestScopeHygiene(unittest.TestCase):
    def test_no_therapeutic_or_immunology_claim_framing(self) -> None:
        violations = check_hygiene.check_scope_hygiene(REPO_ROOT)
        self.assertEqual(
            violations,
            [],
            msg="Therapeutic/claim framing violations found:\n" + "\n".join(violations),
        )

    def test_no_dangling_prior_report_references(self) -> None:
        for rel in ("README.md", "DIAGNOSTICS_REPORT.md", "scripts/build_figures.py"):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
            for phrase in ("prior-report", "prior report", "prior claim", "unverified prior"):
                self.assertNotIn(phrase, txt, f"Dangling reference {phrase!r} found in {rel}")

    def test_legitimate_probe_and_dataset_nouns_present(self) -> None:
        report_md = (REPO_ROOT / "DIAGNOSTICS_REPORT.md").read_text(encoding="utf-8")
        for expected_noun in [
            "Tahoe-100M",
            "K562",
            "PBMC3k",
            "CD8+",
            "IFNG",
            "TNF",
            "B2M",
            "HLA-A",
            "CD274",
            "PPP1R15A",
            "WARS1",
            "Afatinib",
            "Binimetinib",
            "immune_score",
        ]:
            self.assertIn(expected_noun, report_md, f"Expected factual probe/dataset noun missing: {expected_noun}")

    def test_required_caveats_and_provenance_links_present(self) -> None:
        report_md = (REPO_ROOT / "DIAGNOSTICS_REPORT.md").read_text(encoding="utf-8")
        readme_md = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        # 1. Explicit train-set overlap asymmetry
        self.assertIn("fine-tuning corpus", report_md)
        self.assertIn("potentially in-corpus", report_md)
        # 2. Dual raw p and BH-FDR q on dong
        self.assertIn("p_raw", report_md)
        self.assertIn("q_BH", report_md)
        # 3. Scoped Round 13 dedup takeaway (1 drug x 1 cell line x 11 genes)
        self.assertIn("1` drug", report_md)
        self.assertIn("1` cell line", report_md)
        self.assertIn("11` genes", report_md)
        # 4. Provenance doc exists, is linked from README & DIAGNOSTICS_REPORT, and discloses known confounds
        prov_path = REPO_ROOT / "docs" / "inference_provenance.md"
        self.assertTrue(prov_path.is_file())
        self.assertIn("inference_provenance.md", readme_md)
        self.assertIn("inference_provenance.md", report_md)
        prov_md = prov_path.read_text(encoding="utf-8")
        self.assertIn("Known Harness Deviations & Confounds", prov_md)
        self.assertIn("Kekulé", prov_md)
        self.assertIn("Kekulé", report_md)


if __name__ == "__main__":
    unittest.main()
