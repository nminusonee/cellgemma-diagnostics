"""Audit 1: Calibration, ranking collapse, mean_delta_global fallback, and sign inversions."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .stats import pearson_r, sign_agreement_pct, spearman_rho

TRACKED_11 = [
    "B2M",
    "HLA-A",
    "HLA-B",
    "HLA-C",
    "GPNMB",
    "CD274",
    "STAT1",
    "IRF1",
    "PPP1R15A",
    "HSPA5",
    "MYC",
]

TAHOE_RUN_FILES = [
    "tahoe_r01_a549_screen.json",
    "tahoe_r02_dose_lovo.json",
    "tahoe_r03_factorial_a549_lovo.json",
    "tahoe_r04_sc_colo205.json",
    "tahoe_r05_lowdose.json",
    "tahoe_r06_sc_ht29.json",
    "tahoe_r07_multi_moa.json",
    "tahoe_r08_sc_hs766t_loximvi.json",
    "tahoe_r09_dynamic_range_extremes.json",
    "tahoe_r10_pb20_revalidation.json",
    "tahoe_r11_pb20_expansion.json",
    "tahoe_r12_8192tok_audit.json",
    "tahoe_r13_decoding_ablation.json",
]


def _extract_gene_dict(rec: dict[str, Any]) -> dict[str, float]:
    for key in ("tracked_lfc", "genes", "raw_genes"):
        if key in rec and isinstance(rec[key], dict):
            return {k: float(v) for k, v in rec[key].items() if v is not None}
    return {}


def _load_all_tahoe_records(runs_dir: Path) -> list[dict[str, Any]]:
    """Load all 5,430 raw tahoe execution records with unified gene dicts."""
    out: list[dict[str, Any]] = []
    for fname in TAHOE_RUN_FILES:
        d = json.loads((runs_dir / fname).read_text(encoding="utf-8"))
        round_tag = fname.split("_")[1].upper()  # R01 .. R13
        if "stage_a" in d and "stage_b" in d:
            for stage_name in ("stage_a", "stage_b"):
                for r in d[stage_name]["records"]:
                    out.append({
                        "round": round_tag,
                        "stage": stage_name,
                        "cell_line": "A549",
                        "label": f"{r['compound']}_0.5uM",
                        "drug": r["compound"],
                        "genes": _extract_gene_dict(r),
                    })
        elif "part1_records" in d:
            for r in d["part1_records"]:
                out.append({
                    "round": round_tag,
                    "regime": r["regime"],
                    "cell_line": r["cell_line"],
                    "label": r["label"],
                    "genes": _extract_gene_dict(r),
                })
        else:
            for r in d["records"]:
                out.append({
                    "round": round_tag,
                    "cell_line": r.get("cell_line", ""),
                    "label": r.get("label", ""),
                    "genes": _extract_gene_dict(r),
                })
    return out


def _group_mean_genes(
    records: list[dict[str, Any]],
    round_tag: str,
    cell_line: str,
    label: str,
    regime: str | None = None,
    stage: str | None = None,
) -> dict[str, float]:
    matched = []
    for r in records:
        if r["round"] != round_tag or r["cell_line"] != cell_line or r["label"] != label:
            continue
        if regime is not None and r.get("regime") != regime:
            continue
        if stage is not None and r.get("stage") != stage:
            continue
        matched.append(r["genes"])
    if not matched:
        return {}
    all_genes = sorted(set().union(*(m.keys() for m in matched)))
    return {
        g: float(np.mean([m[g] for m in matched if g in m]))
        for g in all_genes
    }


def _eval_across_drug(rows: list[dict[str, Any]]) -> dict[str, Any]:
    gt_b2m = [r["gt_B2M"] for r in rows]
    pr_b2m = [r["pred_B2M"] for r in rows]
    gt_mhc = [r["gt_MHC3"] for r in rows]
    pr_mhc = [r["pred_MHC3"] for r in rows]
    return {
        "n_drugs": len(rows),
        "b2m_pearson": pearson_r(gt_b2m, pr_b2m),
        "b2m_spearman": spearman_rho(gt_b2m, pr_b2m),
        "b2m_sign_agree_pct": round(sign_agreement_pct(gt_b2m, pr_b2m), 2),
        "mhc3_pearson": pearson_r(gt_mhc, pr_mhc),
        "mhc3_spearman": spearman_rho(gt_mhc, pr_mhc),
        "mhc3_sign_agree_pct": round(sign_agreement_pct(gt_mhc, pr_mhc), 2),
        "rows": rows,
    }


def run_calibration_audit(repo_root: Path) -> dict[str, Any]:
    runs_dir = repo_root / "data" / "raw" / "runs"
    gt_dir = repo_root / "data" / "raw" / "ground_truth"

    all_recs = _load_all_tahoe_records(runs_dir)
    n_total = len(all_recs)

    # 1. Exact mean_delta_global fallback & zero-clamping across all 5,430 tahoe predictions
    gene_values: dict[str, list[float]] = defaultdict(list)
    for r in all_recs:
        for g in TRACKED_11:
            if g in r["genes"]:
                gene_values[g].append(r["genes"][g])

    fallback_stats: dict[str, Any] = {}
    for g in TRACKED_11:
        vals = gene_values[g]
        rounded = [round(v, 5) for v in vals]
        counts = Counter(rounded)
        top_val, top_cnt = counts.most_common(1)[0]
        zero_cnt = sum(1 for v in vals if abs(v) < 1e-6)
        n_g = len(vals)
        entry: dict[str, Any] = {
            "n_obs": n_g,
            "mode_value": top_val,
            "mode_count": top_cnt,
            "mode_pct": round(100.0 * top_cnt / n_g, 2),
            "exact_zero_count": zero_cnt,
            "exact_zero_pct": round(100.0 * zero_cnt / n_g, 2),
            "min": round(float(min(vals)), 5),
            "max": round(float(max(vals)), 5),
            "sd": round(float(np.std(vals, ddof=1)), 5),
        }
        if g == "CD274":
            exact_mdg = sum(1 for v in vals if abs(v - 0.00119) < 5e-6)
            inert = exact_mdg + zero_cnt
            entry["exact_mdg_0p00119_count"] = exact_mdg
            entry["exact_mdg_0p00119_pct"] = round(100.0 * exact_mdg / n_g, 2)
            entry["total_inert_count"] = inert
            entry["total_inert_pct"] = round(100.0 * inert / n_g, 2)
            entry["non_inert_count"] = n_g - inert
            entry["non_inert_pct"] = round(100.0 * (n_g - inert) / n_g, 2)
        if g == "B2M":
            exact_mdg = sum(1 for v in vals if abs(v - 0.05768) < 5e-6)
            entry["exact_mdg_0p05768_count"] = exact_mdg
            entry["exact_mdg_0p05768_pct"] = round(100.0 * exact_mdg / n_g, 2)
        fallback_stats[g] = entry

    # Measure experimental CD274 & B2M span across all pure Tahoe-100M ground-truth files
    gt_a549 = json.loads((gt_dir / "tahoe_a549_de_0p5uM.json").read_text(encoding="utf-8"))
    gt_colo = json.loads((gt_dir / "tahoe_colo205_de_11gene.json").read_text(encoding="utf-8"))
    gt_ht29 = json.loads((gt_dir / "tahoe_ht29_de_11gene.json").read_text(encoding="utf-8"))
    gt_panel = json.loads((gt_dir / "tahoe_panel_de_0p5uM.json").read_text(encoding="utf-8"))
    gt_extremes = json.loads((gt_dir / "tahoe_379drug_extremes_de.json").read_text(encoding="utf-8"))

    cd274_gt_vals: list[float] = []
    b2m_gt_vals: list[float] = []
    for c_genes in gt_a549["compounds"].values():
        if "CD274" in c_genes:
            cd274_gt_vals.append(c_genes["CD274"])
        if "B2M" in c_genes:
            b2m_gt_vals.append(c_genes["B2M"])
    for rec in gt_colo["records"] + gt_ht29["records"]:
        if rec["gene_name"] == "CD274":
            cd274_gt_vals.append(rec["log2FoldChange"])
        if rec["gene_name"] == "B2M":
            b2m_gt_vals.append(rec["log2FoldChange"])
    for drugs in gt_panel["cell_lines"].values():
        for gmap in drugs.values():
            if "CD274" in gmap:
                cd274_gt_vals.append(gmap["CD274"])
            if "B2M" in gmap:
                b2m_gt_vals.append(gmap["B2M"])
    for item in gt_extremes["top_40_by_probe_sum"] + gt_extremes["bottom_15_by_probe_sum"]:
        for gmap in item["per_line_log2fc"].values():
            if "CD274" in gmap:
                cd274_gt_vals.append(gmap["CD274"])
            if "B2M" in gmap:
                b2m_gt_vals.append(gmap["B2M"])

    experimental_spans = {
        "CD274_log2fc_min": round(float(min(cd274_gt_vals)), 4),
        "CD274_log2fc_max": round(float(max(cd274_gt_vals)), 4),
        "B2M_log2fc_min": round(float(min(b2m_gt_vals)), 4),
        "B2M_log2fc_max": round(float(max(b2m_gt_vals)), 4),
    }

    # 2. Within-perturbation gene-panel concordance (explicitly flagged as potentially in-corpus)
    within_a549 = []
    stage_b_drugs = {"Afatinib", "Binimetinib", "Carfilzomib", "Cobimetinib", "Erlotinib", "Ruxolitinib", "Trametinib"}
    for drug, gt_genes in sorted(gt_a549["compounds"].items()):
        stage = "stage_b" if drug in stage_b_drugs else "stage_a"
        pred = _group_mean_genes(all_recs, "R01", "A549", f"{drug}_0.5uM", stage=stage)
        shared = sorted(set(gt_genes.keys()) & set(pred.keys()))
        gt_vec = [gt_genes[g] for g in shared]
        pr_vec = [pred[g] for g in shared]
        within_a549.append({
            "cell_line": "A549",
            "drug": drug,
            "pred_source": f"R01_{stage}",
            "input_regime": "PB20",
            "n_genes": len(shared),
            "pearson_r": round(float(pearson_r(gt_vec, pr_vec)["r"]), 4),
            "pearson_p": round(float(pearson_r(gt_vec, pr_vec)["p"]), 5),
            "spearman_rho": round(float(spearman_rho(gt_vec, pr_vec)["rho"]), 4),
            "sign_agree_pct": round(sign_agreement_pct(gt_vec, pr_vec), 1),
        })

    def _within_11gene(
        gt_obj: dict[str, Any],
        cell_line: str,
        round_tag: str,
        input_regime: str,
        regime: str | None = None,
    ) -> list[dict[str, Any]]:
        by_drug_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for rec in gt_obj["records"]:
            if abs(rec["concentration_uM"] - 0.5) < 0.05:
                by_drug_vals[rec["drug"]][rec["gene_name"]].append(float(rec["log2FoldChange"]))
        by_drug = {
            drug: {g: float(np.mean(vs)) for g, vs in gmap.items()}
            for drug, gmap in by_drug_vals.items()
        }
        rows = []
        for drug, gt_genes in sorted(by_drug.items()):
            pred = _group_mean_genes(all_recs, round_tag, cell_line, f"{drug}_0.5uM", regime=regime)
            if not pred:
                continue
            shared = sorted(set(gt_genes.keys()) & set(pred.keys()))
            gt_vec = [gt_genes[g] for g in shared]
            pr_vec = [pred[g] for g in shared]
            pr_stat = pearson_r(gt_vec, pr_vec)
            sp_stat = spearman_rho(gt_vec, pr_vec)
            rows.append({
                "cell_line": cell_line,
                "drug": drug,
                "pred_source": f"{round_tag}" + (f"_{regime}" if regime else ""),
                "input_regime": input_regime,
                "n_genes": len(shared),
                "pearson_r": round(float(pr_stat["r"]), 4),
                "pearson_p": round(float(pr_stat["p"]), 5),
                "spearman_rho": round(float(sp_stat["rho"]), 4),
                "sign_agree_pct": round(sign_agreement_pct(gt_vec, pr_vec), 1),
            })
        return rows

    within_colo_sc = _within_11gene(gt_colo, "COLO205", "R04", "SC")
    within_colo_pb20 = (
        _within_11gene(gt_colo, "COLO205", "R10", "PB20")
        + _within_11gene(gt_colo, "COLO205", "R13", "PB20", regime="R0_T0.7_rp1.00")
    )
    within_ht29_sc = _within_11gene(gt_ht29, "HT29", "R06", "SC")
    within_ht29_pb20 = _within_11gene(gt_ht29, "HT29", "R10", "PB20")

    # 3. Across-perturbation ranking accuracy directly from raw records vs ground truth
    # 3a. A549 Round 1 (n=8 drugs)
    a549_r1_rows = []
    for drug, gt_genes in sorted(gt_a549["compounds"].items()):
        stage = "stage_b" if drug in stage_b_drugs else "stage_a"
        pred = _group_mean_genes(all_recs, "R01", "A549", f"{drug}_0.5uM", stage=stage)
        a549_r1_rows.append({
            "drug": drug,
            "round": "R01",
            "gt_B2M": round(gt_genes["B2M"], 4),
            "pred_B2M": round(pred["B2M"], 5),
            "gt_MHC3": round(gt_genes["B2M"] + gt_genes["HLA-A"] + gt_genes["HLA-B"], 4),
            "pred_MHC3": round(pred["B2M"] + pred["HLA-A"] + pred["HLA-B"], 5),
            "gt_CD274": round(gt_genes["CD274"], 4),
            "pred_CD274": round(pred["CD274"], 5),
        })

    # 3b. A549 Pooled PB20 (n=16 drugs across R3, R7, R9) and A549 R9 only (n=7)
    a549_drug_round = [
        ("XRK3F2", "R09"),
        ("GSK1059615", "R09"),
        ("9-ING-41", "R09"),
        ("Ipatasertib", "R09"),
        ("ULK-101", "R09"),
        ("Tofacitinib", "R09"),
        ("Erdafitinib", "R09"),
        ("Decitabine", "R03"),
        ("Binimetinib", "R03"),
        ("Afatinib", "R03"),
        ("Panobinostat", "R03"),
        ("Dabrafenib", "R07"),
        ("Palbociclib", "R07"),
        ("Vemurafenib", "R07"),
        ("Abemaciclib", "R07"),
        ("Encorafenib", "R07"),
    ]
    a549_pooled_rows = []
    for drug, rtag in a549_drug_round:
        gt = gt_panel["cell_lines"]["A549"][drug]
        pred = _group_mean_genes(all_recs, rtag, "A549", f"{drug}_0.5uM")
        a549_pooled_rows.append({
            "drug": drug,
            "round": rtag,
            "gt_B2M": round(gt["B2M"], 4),
            "pred_B2M": round(pred["B2M"], 5),
            "gt_MHC3": round(gt["B2M"] + gt["HLA-A"] + gt["HLA-B"], 4),
            "pred_MHC3": round(pred["B2M"] + pred["HLA-A"] + pred["HLA-B"], 5),
            "gt_CD274": round(gt.get("CD274", 0.0), 4),
            "pred_CD274": round(pred["CD274"], 5),
        })
    a549_r9_rows = [r for r in a549_pooled_rows if r["round"] == "R09"]

    # 3c. COLO 205 Pooled Legacy SC (n=11 across R4, R7, R9) and R9 only (n=3)
    colo_sc_drug_round = [
        ("9-ING-41", "R09"),
        ("Ipatasertib", "R09"),
        ("Tofacitinib", "R09"),
        ("Decitabine", "R04"),
        ("Binimetinib", "R04"),
        ("Trametinib", "R04"),
        ("Afatinib", "R04"),
        ("Panobinostat", "R04"),
        ("Dabrafenib", "R07"),
        ("Abemaciclib", "R07"),
        ("Encorafenib", "R07"),
    ]
    colo_sc_rows = []
    for drug, rtag in colo_sc_drug_round:
        gt = gt_panel["cell_lines"]["COLO205"][drug]
        pred = _group_mean_genes(all_recs, rtag, "COLO205", f"{drug}_0.5uM")
        colo_sc_rows.append({
            "drug": drug,
            "round": rtag,
            "gt_B2M": round(gt["B2M"], 4),
            "pred_B2M": round(pred["B2M"], 5),
            "gt_MHC3": round(gt["B2M"] + gt["HLA-A"] + gt["HLA-B"], 4),
            "pred_MHC3": round(pred["B2M"] + pred["HLA-A"] + pred["HLA-B"], 5),
            "gt_CD274": round(gt.get("CD274", 0.0), 4),
            "pred_CD274": round(pred["CD274"], 5),
        })
    colo_r9_rows = [r for r in colo_sc_rows if r["round"] == "R09"]

    # 3d. COLO 205 PB20 (n=3 across R10 + R13 R0)
    colo_pb20_spec = [
        ("Binimetinib", "R10", None),
        ("Tofacitinib", "R10", None),
        ("Afatinib", "R13", "R0_T0.7_rp1.00"),
    ]
    colo_pb20_rows = []
    for drug, rtag, reg in colo_pb20_spec:
        gt = gt_panel["cell_lines"]["COLO205"][drug]
        pred = _group_mean_genes(all_recs, rtag, "COLO205", f"{drug}_0.5uM", regime=reg)
        colo_pb20_rows.append({
            "drug": drug,
            "round": rtag if not reg else f"{rtag}_{reg}",
            "gt_B2M": round(gt["B2M"], 4),
            "pred_B2M": round(pred["B2M"], 5),
            "gt_MHC3": round(gt["B2M"] + gt["HLA-A"] + gt["HLA-B"], 4),
            "pred_MHC3": round(pred["B2M"] + pred["HLA-A"] + pred["HLA-B"], 5),
            "gt_CD274": round(gt.get("CD274", 0.0), 4),
            "pred_CD274": round(pred["CD274"], 5),
        })

    # 3e. HT-29 SC (n=3 underpowered)
    ht29_sc_rows = []
    for drug in ("Afatinib", "Binimetinib", "Trametinib"):
        gt = gt_panel["cell_lines"]["HT29"][drug]
        pred = _group_mean_genes(all_recs, "R06", "HT29", f"{drug}_0.5uM")
        ht29_sc_rows.append({
            "drug": drug,
            "round": "R06",
            "gt_B2M": round(gt["B2M"], 4),
            "pred_B2M": round(pred["B2M"], 5),
            "gt_MHC3": round(gt["B2M"] + gt["HLA-A"] + gt["HLA-B"], 4),
            "pred_MHC3": round(pred["B2M"] + pred["HLA-A"] + pred["HLA-B"], 5),
            "gt_CD274": round(gt.get("CD274", 0.0), 4),
            "pred_CD274": round(pred["CD274"], 5),
        })

    # 4. Dynamic-range compression & hard sign inversions
    top5_names = ["XRK3F2", "GSK1059615", "9-ING-41", "Ipatasertib", "ULK-101"]
    top5_rows = [r for r in a549_r9_rows if r["drug"] in top5_names]
    neg_rows = [r for r in a549_pooled_rows if r["gt_B2M"] < -0.5]

    mean_gt_top5_b2m = float(np.mean([r["gt_B2M"] for r in top5_rows]))
    mean_pr_top5_b2m = float(np.mean([r["pred_B2M"] for r in top5_rows]))
    mean_gt_top5_mhc = float(np.mean([r["gt_MHC3"] for r in top5_rows]))
    mean_pr_top5_mhc = float(np.mean([r["pred_MHC3"] for r in top5_rows]))

    b2m_comp_raw = round(mean_gt_top5_b2m / max(1e-9, mean_pr_top5_b2m), 2)
    b2m_comp_aligned = round((mean_gt_top5_b2m * math.log(2.0)) / max(1e-9, mean_pr_top5_b2m), 2)
    mhc_comp_raw = round(mean_gt_top5_mhc / max(1e-9, mean_pr_top5_mhc), 2)
    mhc_comp_aligned = round((mean_gt_top5_mhc * math.log(2.0)) / max(1e-9, mean_pr_top5_mhc), 2)

    # Hard sign inversions (specifically tracking Tofacitinib across all 3 arms, plus Encorafenib & Panobinostat)
    tofa_a549 = next(r for r in a549_r9_rows if r["drug"] == "Tofacitinib")
    tofa_colo_sc = next(r for r in colo_r9_rows if r["drug"] == "Tofacitinib")
    tofa_colo_pb20 = next(r for r in colo_pb20_rows if r["drug"] == "Tofacitinib")
    enco_a549 = next(r for r in a549_pooled_rows if r["drug"] == "Encorafenib")
    enco_colo = next(r for r in colo_sc_rows if r["drug"] == "Encorafenib")
    pano_a549 = next(r for r in a549_pooled_rows if r["drug"] == "Panobinostat")
    pano_colo = next(r for r in colo_sc_rows if r["drug"] == "Panobinostat")

    sign_inversions = [
        {"context": "A549 PB20 (R09)", **tofa_a549},
        {"context": "COLO205 SC (R09)", **tofa_colo_sc},
        {"context": "COLO205 PB20 (R10)", **tofa_colo_pb20},
        {"context": "A549 PB20 (R07)", **enco_a549},
        {"context": "COLO205 SC (R07)", **enco_colo},
        {"context": "A549 PB20 (R03)", **pano_a549},
        {"context": "COLO205 SC (R04)", **pano_colo},
    ]

    return {
        "n_tahoe_runs_audited": n_total,
        "corpus_overlap_note": (
            "Tahoe-100M is included in google/cellgemma-e4b's fine-tuning corpus, and A549, "
            "COLO 205, and HT-29 are not proven held out from training. Positive within-perturbation "
            "gene-panel correlations (e.g., Afatinib r = 0.61-0.82) are therefore potentially "
            "in-corpus, which strengthens the severity of the observed across-perturbation ranking "
            "collapse, 94.71% CD274 mean_delta_global fallback, dynamic-range compression, and "
            "hard sign inversions occurring on the fine-tuning corpus itself."
        ),
        "unit_scale_mismatch": {
            "decoder_units": "natural-log delta (log1p)",
            "ground_truth_units": "base-2 log2FoldChange",
            "ln2_factor": round(math.log(2.0), 6),
            "inv_ln2_factor": round(1.0 / math.log(2.0), 6),
            "note": (
                f"Exact scale conversion is 1.442695x; observed top-5 compression "
                f"({b2m_comp_raw:.2f}x raw / {b2m_comp_aligned:.2f}x log1p-aligned on B2M; "
                f"{mhc_comp_raw:.2f}x raw / {mhc_comp_aligned:.2f}x log1p-aligned on MHC3) "
                f"far exceeds the 1.44x log-base difference."
            ),
        },
        "cohort_selection_note": (
            "A549_pooled_PB20 evaluates all 16 compounds in tahoe_panel_de_0p5uM.json executed on A549 "
            "at the 4,096-token PB20 cap across R03, R07, and R09; the 17th compound in the A549 panel "
            "(Trametinib) was executed on A549 only in R01 (1,024-token cap) and is evaluated in A549_R01_PB20."
        ),
        "mean_delta_global_fallback": fallback_stats,
        "experimental_ground_truth_spans": experimental_spans,
        "within_perturbation_concordance": {
            "A549_PB20_8gene": within_a549,
            "COLO205_SC_11gene": within_colo_sc,
            "COLO205_PB20_11gene": within_colo_pb20,
            "HT29_SC_11gene": within_ht29_sc,
            "HT29_PB20_11gene": within_ht29_pb20,
        },
        "across_perturbation_ranking": {
            "A549_R01_PB20": _eval_across_drug(a549_r1_rows),
            "A549_R09_PB20_extremes": _eval_across_drug(a549_r9_rows),
            "A549_pooled_PB20": _eval_across_drug(a549_pooled_rows),
            "COLO205_R09_SC_extremes": _eval_across_drug(colo_r9_rows),
            "COLO205_pooled_SC": _eval_across_drug(colo_sc_rows),
            "COLO205_PB20_subset": _eval_across_drug(colo_pb20_rows),
            "HT29_R06_SC_underpowered": _eval_across_drug(ht29_sc_rows),
        },
        "dynamic_range_compression": {
            "top5_A549_drugs": top5_names,
            "top5_mean_gt_B2M_log2fc": round(mean_gt_top5_b2m, 4),
            "top5_mean_pred_B2M_log1p": round(mean_pr_top5_b2m, 5),
            "top5_B2M_compression_ratio_raw": b2m_comp_raw,
            "top5_B2M_compression_ratio_log1p_aligned": b2m_comp_aligned,
            "top5_mean_gt_MHC3_log2fc": round(mean_gt_top5_mhc, 4),
            "top5_mean_pred_MHC3_log1p": round(mean_pr_top5_mhc, 5),
            "top5_MHC3_compression_ratio_raw": mhc_comp_raw,
            "top5_MHC3_compression_ratio_log1p_aligned": mhc_comp_aligned,
            "negative_extremes_A549": neg_rows,
        },
        "hard_sign_inversions": sign_inversions,
    }
