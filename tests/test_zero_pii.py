"""Portable public zero-PII, packaging, and binary PNG metadata hygiene tests.

Runs deterministic static checks (safe on any contributor's machine regardless of OS username/hostname).
Maintainers can additionally run `python scripts/check_hygiene.py --check-local-identity` pre-push.
"""
from __future__ import annotations

import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_hygiene  # noqa: E402


class TestZeroPII(unittest.TestCase):
    def test_zero_static_pii_across_repo(self) -> None:
        violations = check_hygiene.check_zero_pii(REPO_ROOT, check_local_identity=False)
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

    def test_license_and_pyproject_metadata_valid(self) -> None:
        lic = REPO_ROOT / "LICENSE.md"
        self.assertTrue(lic.is_file(), "LICENSE.md is missing")
        self.assertIn("MIT License", lic.read_text(encoding="utf-8"))

        pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproject_data["project"]["license"], {"file": "LICENSE.md"})
        self.assertEqual(pyproject_data["project"]["authors"][0]["name"], "nminusonee")
        self.assertEqual(list(REPO_ROOT.rglob("kernel-metadata.json")), [])

    def test_git_config_gated_behind_check_local_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            git_dir = root / ".git"
            git_dir.mkdir()
            dummy_email = "external" + "@" + "example.org"
            (git_dir / "config").write_text(
                f"[user]\n\tname = External Contributor\n\temail = {dummy_email}\n",
                encoding="utf-8",
            )
            self.assertEqual(check_hygiene.check_zero_pii(root, check_local_identity=False), [])
            local_hits = check_hygiene.check_zero_pii(root, check_local_identity=True)
            self.assertTrue(any("[EMAIL]" in h for h in local_hits), f"Expected .git/config email hit, got: {local_hits}")


if __name__ == "__main__":
    unittest.main()
