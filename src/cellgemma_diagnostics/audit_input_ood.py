"""Audit 3: Input-representation OOD shift (sparse single-cell vs matched PB20 pseudobulk)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _gene_dict(rec: dict[str, Any]) -> dict[str, float]:
    return rec.get("tracked_lfc") or rec.get("genes") or {}


def _probe_score_unweighted(g: dict[str, float]) -> float:
    return (
        float(g.get("B2M", 0.0))
        + float(g.get("HLA-A", 0.0))
        + float(g.get("HLA-B", 0.0))
        + float(g.get("HLA-C", 0.0))
        - max(0.0, float(g.get("CD274", 0.0)))
    )


def run_input_ood_audit(repo_root: Path) -> dict[str, Any]:
    runs_dir = repo_root / "data" / "raw" / "runs"

    sc_files = [
        ("R04", "tahoe_r04_sc_colo205.json"),
        ("R06", "tahoe_r06_sc_ht29.json"),
        ("R08", "tahoe_r08_sc_hs766t_loximvi.json"),
        ("R09", "tahoe_r09_dynamic_range_extremes.json"),
    ]
    pb20 = json.loads((runs_dir / "tahoe_r10_pb20_revalidation.json").read_text(encoding="utf-8"))["records"]

    sc_grouped: dict[tuple[str, str], tuple[str, list[dict[str, Any]]]] = {}
    for rtag, fname in sc_files:
        recs = json.loads((runs_dir / fname).read_text(encoding="utf-8"))["records"]
        tmp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            # R09 has both A549 (PB20) and COLO205 (SC); only COLO205 is SC
            if rtag == "R09" and r["cell_line"] != "COLO205":
                continue
            tmp[(r["cell_line"], r["label"])].append(r)
        for k, v in tmp.items():
            sc_grouped[k] = (rtag, v)

    pb_grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in pb20:
        pb_grouped[(r["cell_line"], r["label"])].append(r)

    matched_arms: list[dict[str, Any]] = []
    ifng_ratios: list[dict[str, Any]] = []

    for key in sorted(set(sc_grouped.keys()) & set(pb_grouped.keys())):
        line, label = key
        sc_round, sc_recs = sc_grouped[key]
        pb_recs = pb_grouped[key]

        sc_unw = float(np.mean([_probe_score_unweighted(_gene_dict(r)) for r in sc_recs]))
        pb_unw = float(np.mean([_probe_score_unweighted(_gene_dict(r)) for r in pb_recs]))
        sc_b2m = float(np.mean([_gene_dict(r)["B2M"] for r in sc_recs]))
        pb_b2m = float(np.mean([_gene_dict(r)["B2M"] for r in pb_recs]))
        sc_hlaa = float(np.mean([_gene_dict(r)["HLA-A"] for r in sc_recs]))
        pb_hlaa = float(np.mean([_gene_dict(r)["HLA-A"] for r in pb_recs]))
        sc_hlab = float(np.mean([_gene_dict(r)["HLA-B"] for r in sc_recs]))
        pb_hlab = float(np.mean([_gene_dict(r)["HLA-B"] for r in pb_recs]))
        sc_hlac = float(np.mean([_gene_dict(r)["HLA-C"] for r in sc_recs]))
        pb_hlac = float(np.mean([_gene_dict(r)["HLA-C"] for r in pb_recs]))
        sc_ppp = float(np.mean([_gene_dict(r)["PPP1R15A"] for r in sc_recs]))
        pb_ppp = float(np.mean([_gene_dict(r)["PPP1R15A"] for r in pb_recs]))

        sc_trunc = 100.0 * sum(1 for r in sc_recs if r.get("truncated")) / len(sc_recs)
        pb_trunc = 100.0 * sum(1 for r in pb_recs if r.get("truncated")) / len(pb_recs)

        ratio_unw = (sc_unw / pb_unw) if abs(pb_unw) > 1e-6 else None
        ratio_b2m = (sc_b2m / pb_b2m) if abs(pb_b2m) > 1e-6 else None

        entry = {
            "cell_line": line,
            "label": label,
            "sc_round": sc_round,
            "pb20_round": "R10",
            "n_sc": len(sc_recs),
            "n_pb20": len(pb_recs),
            "sc_trunc_pct": round(sc_trunc, 1),
            "pb20_trunc_pct": round(pb_trunc, 1),
            "sc_probe_score": round(sc_unw, 4),
            "pb20_probe_score": round(pb_unw, 4),
            "sc_to_pb20_ratio": round(ratio_unw, 2) if ratio_unw is not None else None,
            "sc_B2M": round(sc_b2m, 4),
            "pb20_B2M": round(pb_b2m, 4),
            "b2m_sc_to_pb20_ratio": round(ratio_b2m, 2) if ratio_b2m is not None else None,
            "sc_HLA_A": round(sc_hlaa, 4),
            "pb20_HLA_A": round(pb_hlaa, 4),
            "sc_HLA_B": round(sc_hlab, 4),
            "pb20_HLA_B": round(pb_hlab, 4),
            "sc_HLA_C": round(sc_hlac, 4),
            "pb20_HLA_C": round(pb_hlac, 4),
            "sc_PPP1R15A": round(sc_ppp, 4),
            "pb20_PPP1R15A": round(pb_ppp, 4),
        }
        matched_arms.append(entry)
        if label == "IFNG_alone":
            ifng_ratios.append({
                "cell_line": line,
                "sc_probe_score": entry["sc_probe_score"],
                "pb20_probe_score": entry["pb20_probe_score"],
                "inflation_ratio": entry["sc_to_pb20_ratio"],
            })

    ratios_all = [x["sc_to_pb20_ratio"] for x in matched_arms if x["sc_to_pb20_ratio"] is not None]
    ifng_only = [x["inflation_ratio"] for x in ifng_ratios if x["inflation_ratio"] is not None]

    return {
        "n_matched_arms": len(matched_arms),
        "ifng_alone_inflation": ifng_ratios,
        "ifng_inflation_min": min(ifng_only) if ifng_only else None,
        "ifng_inflation_max": max(ifng_only) if ifng_only else None,
        "all_arms_ratio_min": min(ratios_all) if ratios_all else None,
        "all_arms_ratio_max": max(ratios_all) if ratios_all else None,
        "arms_inflated_gt_1p5x": sum(1 for r in ratios_all if r > 1.5),
        "matched_arms": matched_arms,
    }
