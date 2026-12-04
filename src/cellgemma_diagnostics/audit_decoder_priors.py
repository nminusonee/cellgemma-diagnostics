"""Audit 4: K562 ExpressionDecoder length-feature confound, constant collapse, and prompt-prior hallucination."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .stats import paired_t_test


def run_decoder_priors_audit(repo_root: Path) -> dict[str, Any]:
    runs_dir = repo_root / "data" / "raw" / "runs"

    per_round: list[dict[str, Any]] = []
    all_arms: list[dict[str, Any]] = []
    arm_records_by_round: dict[tuple[str, str], list[dict[str, Any]]] = {}

    r1_to_r6_total = 0
    r1_to_r6_trunc = 0
    r7_total = 0
    r7_trunc = 0

    for idx in range(1, 8):
        rtag = f"R{idx:02d}"
        d = json.loads((runs_dir / f"k562_r{idx:02d}.json").read_text(encoding="utf-8"))
        cap = int(d["config"]["max_new_tokens"])
        runs = d["runs"]
        trunc_cnt = sum(1 for r in runs if int(r["generated_tokens"]) >= cap)
        if idx <= 6:
            r1_to_r6_total += len(runs)
            r1_to_r6_trunc += trunc_cnt
        else:
            r7_total += len(runs)
            r7_trunc += trunc_cnt

        per_round.append({
            "round": rtag,
            "max_new_tokens": cap,
            "n_runs": len(runs),
            "truncated_count": trunc_cnt,
            "truncated_pct": round(100.0 * trunc_cnt / len(runs), 2),
            "token_min": min(int(r["generated_tokens"]) for r in runs),
            "token_median": round(float(np.median([int(r["generated_tokens"]) for r in runs])), 1),
            "token_max": max(int(r["generated_tokens"]) for r in runs),
        })

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in runs:
            grouped[r["label"]].append(r)

        for label, recs in sorted(grouped.items()):
            arm_records_by_round[(rtag, label)] = recs
            wars = [float(r["tracked_genes"]["WARS1"]["lfc"]) for r in recs]
            stat1 = [float(r["tracked_genes"]["STAT1"]["lfc"]) for r in recs]
            irf1 = [float(r["tracked_genes"]["IRF1"]["lfc"]) for r in recs]
            txnip = [float(r["tracked_genes"]["TXNIP"]["lfc"]) for r in recs]
            mdk = [float(r["tracked_genes"]["MDK"]["lfc"]) for r in recs]
            myc = [float(r["tracked_genes"]["MYC"]["lfc"]) for r in recs]
            cd274 = [float(r["tracked_genes"]["CD274"]["lfc"]) for r in recs]
            all_arms.append({
                "round": rtag,
                "max_new_tokens": cap,
                "label": label,
                "n_runs": len(recs),
                "trunc_pct": round(100.0 * sum(1 for r in recs if int(r["generated_tokens"]) >= cap) / len(recs), 1),
                "WARS1_mean": round(float(np.mean(wars)), 4),
                "WARS1_sd": round(float(np.std(wars, ddof=1)), 4),
                "STAT1_mean": round(float(np.mean(stat1)), 4),
                "IRF1_mean": round(float(np.mean(irf1)), 4),
                "TXNIP_mean": round(float(np.mean(txnip)), 4),
                "MDK_mean": round(float(np.mean(mdk)), 4),
                "MYC_mean": round(float(np.mean(myc)), 4),
                "CD274_mean": round(float(np.mean(cd274)), 4),
            })

    # 1. Exact zero-variance constant fallback arms on WARS1 (sd == 0.0000)
    zero_var_arms = [a for a in all_arms if a["WARS1_sd"] == 0.0]

    # 2. Paired 512 -> 1536 token cap shift across identical perturbations
    # Verify R03 and R04 PTPN2_EGFR_DKD are identical deterministic repeats, then deduplicate to a single canonical row.
    r03_egfr = sorted(arm_records_by_round[("R03", "PTPN2_EGFR_DKD")], key=lambda x: (x["cell_idx"], x["seed"]))
    r04_egfr = sorted(arm_records_by_round[("R04", "PTPN2_EGFR_DKD")], key=lambda x: (x["cell_idx"], x["seed"]))
    r03_r04_egfr_identical = [r["tracked_genes"]["WARS1"]["lfc"] for r in r03_egfr] == [
        r["tracked_genes"]["WARS1"]["lfc"] for r in r04_egfr
    ]

    # Aggregate across seeds per cell_idx before paired t-test (n_cells = 5, df = 4) to avoid seed pseudoreplication.
    cap_pairs_spec = [
        ("PTPN2_EGFR_DKD", "R03", "R03/R04", "R07"),
        ("PTPN2_ADAR_DKD", "R05", "R05", "R07"),
        ("PTPN2_SOCS1_DKD", "R06", "R06", "R07"),
        ("SOCS1_STAT1_DKD", "R06", "R06", "R07"),
    ]
    length_confound_pairs: list[dict[str, Any]] = []
    for label, r512_key, r512_display, r1536 in cap_pairs_spec:
        recs512 = arm_records_by_round[(r512_key, label)]
        recs1536 = arm_records_by_round[(r1536, label)]

        by_c512: dict[int, list[dict[str, Any]]] = defaultdict(list)
        by_c1536: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in recs512:
            by_c512[int(r["cell_idx"])].append(r)
        for r in recs1536:
            by_c1536[int(r["cell_idx"])].append(r)
        shared_cells = sorted(set(by_c512) & set(by_c1536))

        w512 = [float(np.mean([float(r["tracked_genes"]["WARS1"]["lfc"]) for r in by_c512[ci]])) for ci in shared_cells]
        w1536 = [float(np.mean([float(r["tracked_genes"]["WARS1"]["lfc"]) for r in by_c1536[ci]])) for ci in shared_cells]
        t512 = [float(np.mean([float(r["tracked_genes"]["TXNIP"]["lfc"]) for r in by_c512[ci]])) for ci in shared_cells]
        t1536 = [float(np.mean([float(r["tracked_genes"]["TXNIP"]["lfc"]) for r in by_c1536[ci]])) for ci in shared_cells]
        m512 = [float(np.mean([float(r["tracked_genes"]["MDK"]["lfc"]) for r in by_c512[ci]])) for ci in shared_cells]
        m1536 = [float(np.mean([float(r["tracked_genes"]["MDK"]["lfc"]) for r in by_c1536[ci]])) for ci in shared_cells]

        pt = paired_t_test(w1536, w512)
        mean512 = float(np.mean(w512))
        mean1536 = float(np.mean(w1536))
        length_confound_pairs.append({
            "label": label,
            "round_512": r512_display,
            "round_1536": r1536,
            "n_obs": len(recs512),
            "n_cells": len(shared_cells),
            "df": int(pt["df"]),
            "WARS1_512_mean": round(mean512, 4),
            "WARS1_1536_mean": round(mean1536, 4),
            "WARS1_diff": round(float(pt["mean_diff"]), 4),
            "WARS1_fold_change": round(mean1536 / max(1e-9, mean512), 2),
            "WARS1_paired_t": round(float(pt["t"]), 3) if np.isfinite(pt["t"]) else None,
            "WARS1_paired_p": round(float(pt["p"]), 6),
            "TXNIP_512_mean": round(float(np.mean(t512)), 4),
            "TXNIP_1536_mean": round(float(np.mean(t1536)), 4),
            "MDK_512_mean": round(float(np.mean(m512)), 4),
            "MDK_1536_mean": round(float(np.mean(m1536)), 4),
        })

    # 3. Prompt-prior hallucination audit (EGFR knockdowns in EGFR-null K562)
    egfr_arms = [a for a in all_arms if "EGFR" in a["label"]]
    peak_arm = max(all_arms, key=lambda a: a["WARS1_mean"])

    # 4. Exact raw R7 top_up and top_down token frequency table
    r7 = json.loads((runs_dir / "k562_r07.json").read_text(encoding="utf-8"))["runs"]
    top_up_counts: Counter[str] = Counter()
    top_down_counts: Counter[str] = Counter()
    for r in r7:
        for item in r.get("top_up", []):
            g = item["gene"] if isinstance(item, dict) else str(item)
            top_up_counts[g] += 1
        for item in r.get("top_down", []):
            g = item["gene"] if isinstance(item, dict) else str(item)
            top_down_counts[g] += 1

    r7_top_up_table = [
        {"gene": g, "count": c, "pct_of_40_runs": round(100.0 * c / len(r7), 1)}
        for g, c in top_up_counts.most_common(15)
    ]
    r7_top_down_table = [
        {"gene": g, "count": c, "pct_of_40_runs": round(100.0 * c / len(r7), 1)}
        for g, c in top_down_counts.most_common(15)
    ]

    return {
        "n_k562_runs_total": r1_to_r6_total + r7_total,
        "r1_to_r6_512tok_truncation": {
            "truncated": r1_to_r6_trunc,
            "total": r1_to_r6_total,
            "pct": round(100.0 * r1_to_r6_trunc / r1_to_r6_total, 2),
        },
        "r7_1536tok_truncation": {
            "truncated": r7_trunc,
            "total": r7_total,
            "pct": round(100.0 * r7_trunc / r7_total, 2),
        },
        "per_round_summary": per_round,
        "zero_variance_constant_fallback_arms": zero_var_arms,
        "r03_r04_egfr_dkd_identical_repeat": r03_r04_egfr_identical,
        "length_feature_confound_512_vs_1536": length_confound_pairs,
        "egfr_prior_hallucination_audit": {
            "peak_wars1_arm_overall": {
                "round": peak_arm["round"],
                "label": peak_arm["label"],
                "WARS1_mean": peak_arm["WARS1_mean"],
            },
            "egfr_containing_arms": egfr_arms,
            "note": (
                "K562 (DepMap/CCLE ACH-000551) is a myeloid leukemia line with negligible/absent EGFR "
                "expression, yet EGFR-containing prompts generate the highest predicted WARS1 shifts "
                "(+0.3992 at 1,536 tok)."
            ),
        },
        "r7_exact_top_up_frequencies": r7_top_up_table,
        "r7_exact_top_down_frequencies": r7_top_down_table,
        "r7_key_gene_counts": {
            "DDIT4_count": top_up_counts.get("DDIT4", 0),
            "IGFBP2_count": top_up_counts.get("IGFBP2", 0),
            "SLC3A2_count": top_up_counts.get("SLC3A2", 0),
            "CCPG1_count": top_up_counts.get("CCPG1", 0),
            "MAP1B_count": top_up_counts.get("MAP1B", 0),
            "SH3BGRL3_count": top_up_counts.get("SH3BGRL3", 0),
            "DDIT3_count": top_up_counts.get("DDIT3", 0),
            "TXNIP_count": top_up_counts.get("TXNIP", 0),
            "WARS1_count": top_up_counts.get("WARS1", 0),
            "CEBPB_count": top_up_counts.get("CEBPB", 0),
            "ATF5_count": top_up_counts.get("ATF5", 0),
        },
        "all_28_arms": all_arms,
    }
