"""Audit 6: Experimental design hygiene — control pseudoreplication and legacy composite-metric leakage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _pairwise_corr_stats(expr_matrix: np.ndarray) -> dict[str, float]:
    """Compute min, mean, max off-diagonal pairwise Pearson r across profile rows."""
    corr = np.corrcoef(expr_matrix)
    n = corr.shape[0]
    tri = corr[np.triu_indices(n, k=1)]
    return {
        "n_pairs": int(tri.size),
        "pairwise_r_min": round(float(np.min(tri)), 4),
        "pairwise_r_mean": round(float(np.mean(tri)), 4),
        "pairwise_r_max": round(float(np.max(tri)), 4),
    }


def run_design_hygiene_audit(repo_root: Path) -> dict[str, Any]:
    ctrls_dir = repo_root / "data" / "raw" / "controls"
    runs_dir = repo_root / "data" / "raw" / "runs"

    # 1. Control pseudoreplication audit across all 10 raw control cohorts
    cohorts: list[dict[str, Any]] = []
    for p in sorted(ctrls_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        cells = d["cells"]
        mat = np.asarray([c["expression"] for c in cells], dtype=float)
        nnz = [int(np.count_nonzero(row > 0)) for row in mat]
        pstats = _pairwise_corr_stats(mat)

        # Unique samples / plates where available
        samples: set[str] = set()
        plates: set[str] = set()
        for c in cells:
            for s in c.get("samples", []):
                samples.add(str(s))
            for pl in c.get("plates", []):
                plates.add(str(pl))

        decoder = "dong" if p.name.startswith("dong_") else "tahoe"
        cohorts.append({
            "file": p.name,
            "decoder": decoder,
            "cell_line": d.get("cell_line") or d.get("cell_type"),
            "n_profiles": len(cells),
            "n_genes": len(d["genes"]),
            "nnz_min": min(nnz),
            "nnz_mean": round(float(np.mean(nnz)), 1),
            "nnz_max": max(nnz),
            "n_unique_samples": len(samples) if samples else None,
            "n_unique_plates": len(plates) if plates else None,
            **pstats,
        })

    tahoe_cohorts = [c for c in cohorts if c["decoder"] == "tahoe"]
    dong_cohorts = [c for c in cohorts if c["decoder"] == "dong"]

    # 2. Legacy composite-metric leakage audit (GPNMB 0.25x vs 1.0x weighting drift in stored `immune_score`)
    scored_files = [
        ("R09", "tahoe_r09_dynamic_range_extremes.json", "immune_score", "genes"),
        ("R10", "tahoe_r10_pb20_revalidation.json", "immune_score", "genes"),
        ("R11", "tahoe_r11_pb20_expansion.json", "immune_score", "genes"),
        ("R12", "tahoe_r12_8192tok_audit.json", "immune_score", "genes"),
        ("R13_P1", "tahoe_r13_decoding_ablation.json", "raw_immune_score", "raw_genes"),
    ]
    metric_drift_rows: list[dict[str, Any]] = []
    for rtag, fname, score_key, gene_key in scored_files:
        d = json.loads((runs_dir / fname).read_text(encoding="utf-8"))
        recs = d["part1_records"] if "part1_records" in d else d["records"]

        diffs_0 = []
        diffs_025 = []
        diffs_100 = []
        gpnmb_vals = []
        for r in recs:
            stored = float(r[score_key])
            g = r[gene_key]
            base4 = (
                float(g.get("B2M", 0.0))
                + float(g.get("HLA-A", 0.0))
                + float(g.get("HLA-B", 0.0))
                + float(g.get("HLA-C", 0.0))
                - max(0.0, float(g.get("CD274", 0.0)))
            )
            gpnmb = float(g.get("GPNMB", 0.0))
            gpnmb_vals.append(gpnmb)
            diffs_0.append(abs(stored - base4))
            diffs_025.append(abs(stored - (base4 + 0.25 * gpnmb)))
            diffs_100.append(abs(stored - (base4 + 1.00 * gpnmb)))

        mae_0 = float(np.mean(diffs_0))
        mae_025 = float(np.mean(diffs_025))
        mae_100 = float(np.mean(diffs_100))
        inferred_weight = min(
            [(mae_0, "0.00x (4-gene only)"), (mae_025, "0.25x GPNMB"), (mae_100, "1.00x GPNMB")],
            key=lambda x: x[0],
        )[1]

        metric_drift_rows.append({
            "round": rtag,
            "n_records": len(recs),
            "inferred_stored_formula": inferred_weight,
            "mae_vs_4gene_no_gpnmb": round(mae_0, 5),
            "mae_vs_0p25x_gpnmb": round(mae_025, 5),
            "mae_vs_1p00x_gpnmb": round(mae_100, 5),
            "max_abs_diff_vs_4gene": round(float(max(diffs_0)), 5),
            "mean_GPNMB_lfc": round(float(np.mean(gpnmb_vals)), 5),
        })

    return {
        "control_pseudoreplication": {
            "n_cohorts": len(cohorts),
            "tahoe_pairwise_r_range": [
                min(c["pairwise_r_min"] for c in tahoe_cohorts),
                max(c["pairwise_r_max"] for c in tahoe_cohorts),
            ],
            "dong_pairwise_r_range": [
                min(c["pairwise_r_min"] for c in dong_cohorts),
                max(c["pairwise_r_max"] for c in dong_cohorts),
            ],
            "note": (
                "Control pseudobulk profiles are resampled from 2-3 DMSO wells on a single plate "
                "(tahoe) or 1 PBMC3k donor (dong), producing pairwise Pearson r = 0.770-0.925 (tahoe) "
                "and 0.887-0.917 (dong). Treating these pseudobulks as independent biological replicates "
                "inflates effective sample size and shrinks standard errors."
            ),
            "cohorts": cohorts,
        },
        "legacy_composite_metric_leakage": {
            "note": (
                "The legacy stored `immune_score` field was not formula-invariant across rounds "
                "(mixing GPNMB at 0.25x vs 1.0x weights or omitting it). All cross-round comparisons "
                "in this repository recompute the unweighted 4-gene probe sum (B2M + HLA-A + HLA-B + "
                "HLA-C - max(0, CD274)) directly from per-gene arrays."
            ),
            "by_round": metric_drift_rows,
        },
    }
