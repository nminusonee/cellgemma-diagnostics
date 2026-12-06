"""Audit 5: Double-OOD prompt composition, dong cross-decoder degradation, and rollout v1-v4 structural flaws."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .stats import bh_fdr, one_sample_t_test, paired_t_test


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


def _cell_means(recs: list[dict[str, Any]]) -> dict[int, float]:
    by_c: dict[int, list[float]] = defaultdict(list)
    for r in recs:
        by_c[int(r["cell_idx"])].append(_probe_score_unweighted(_gene_dict(r)))
    return {ci: float(np.mean(vals)) for ci, vals in sorted(by_c.items())}


def run_ood_composition_audit(repo_root: Path) -> dict[str, Any]:
    runs_dir = repo_root / "data" / "raw" / "runs"

    # 1. Double-OOD combinatorial additivity & monotonicity across 9 PB20 cell lines
    # R03: A549, LoVo | R10: COLO205, HT29, Hs766T, LOX_IMVI | R11: HS578T, KATOIII, SNU423
    r03 = json.loads((runs_dir / "tahoe_r03_factorial_a549_lovo.json").read_text(encoding="utf-8"))["records"]
    r10 = json.loads((runs_dir / "tahoe_r10_pb20_revalidation.json").read_text(encoding="utf-8"))["records"]
    r11 = json.loads((runs_dir / "tahoe_r11_pb20_expansion.json").read_text(encoding="utf-8"))["records"]

    factorial_specs = [
        ("R03", r03, "A549", "Binimetinib_0.5uM", "IFNG_alone", "Combo_Binimetinib+IFNG", True),
        ("R03", r03, "A549", "Afatinib_0.5uM", "IFNG_alone", "Combo_Afatinib+IFNG", False),
        ("R03", r03, "A549", "Decitabine_0.5uM", "IFNG_alone", "Combo_Decitabine+IFNG", False),
        ("R03", r03, "A549", "Erlotinib_0.5uM", "IFNG_alone", "Combo_Erlotinib+IFNG", False),
        ("R03", r03, "LoVo", "Binimetinib_0.5uM", "IFNG_alone", "Combo_Binimetinib+IFNG", True),
        ("R03", r03, "LoVo", "Afatinib_0.5uM", "IFNG_alone", "Combo_Afatinib+IFNG", False),
        ("R10", r10, "COLO205", "Binimetinib_0.5uM", "IFNG_alone", "Combo_Binimetinib+IFNG", True),
        ("R10", r10, "HT29", "Binimetinib_0.5uM", "IFNG_alone", "Combo_Binimetinib+IFNG", True),
        ("R10", r10, "Hs766T", "Binimetinib_0.5uM", "IFNG_alone", "Combo_Binimetinib+IFNG", True),
        ("R10", r10, "LOX_IMVI", "Trametinib_0.5uM", "IFNG_alone", "Combo_Trametinib+IFNG", True),
        ("R11", r11, "HS578T", "Binimetinib_0.5uM", "IFNG_alone", "Combo_Binimetinib+IFNG", True),
        ("R11", r11, "KATOIII", "Binimetinib_0.5uM", "IFNG_alone", "Combo_Binimetinib+IFNG", True),
        ("R11", r11, "SNU423", "Binimetinib_0.5uM", "IFNG_alone", "Combo_Binimetinib+IFNG", True),
    ]

    factorial_rows: list[dict[str, Any]] = []
    for rtag, pool, line, d_lab, i_lab, c_lab, is_mek9 in factorial_specs:
        d_recs = [r for r in pool if r["cell_line"] == line and r["label"] == d_lab]
        i_recs = [r for r in pool if r["cell_line"] == line and r["label"] == i_lab]
        c_recs = [r for r in pool if r["cell_line"] == line and r["label"] == c_lab]

        d_cm = _cell_means(d_recs)
        i_cm = _cell_means(i_recs)
        c_cm = _cell_means(c_recs)
        shared = sorted(set(d_cm) & set(i_cm) & set(c_cm))

        add_resids = [c_cm[ci] - d_cm[ci] - i_cm[ci] for ci in shared]
        hsa_resids = [c_cm[ci] - max(d_cm[ci], i_cm[ci]) for ci in shared]
        t_add = one_sample_t_test(add_resids, 0.0)
        t_hsa = one_sample_t_test(hsa_resids, 0.0)

        c_trunc = 100.0 * sum(1 for r in c_recs if r.get("truncated")) / len(c_recs)
        i_trunc = 100.0 * sum(1 for r in i_recs if r.get("truncated")) / len(i_recs)

        factorial_rows.append({
            "round": rtag,
            "cell_line": line,
            "drug_arm": d_lab,
            "combo_arm": c_lab,
            "is_primary_9line_mek": is_mek9,
            "n_profiles": len(shared),
            "df": len(shared) - 1,
            "drug_mean": round(float(np.mean([d_cm[ci] for ci in shared])), 4),
            "ifng_mean": round(float(np.mean([i_cm[ci] for ci in shared])), 4),
            "combo_mean": round(float(np.mean([c_cm[ci] for ci in shared])), 4),
            "combo_trunc_pct": round(c_trunc, 1),
            "ifng_trunc_pct": round(i_trunc, 1),
            "additivity_residual": round(float(t_add["mean_diff"]), 4),
            "additivity_p": round(float(t_add["p"]), 6),
            "monotonicity_hsa_delta": round(float(t_hsa["mean_diff"]), 4),
            "monotonicity_hsa_p": round(float(t_hsa["p"]), 6),
        })

    # Apply BH-FDR across all 13 PB20 factorial pairs and across the primary 9-line MEK+IFNG panel
    add_q_all = bh_fdr([r["additivity_p"] for r in factorial_rows])
    hsa_q_all = bh_fdr([r["monotonicity_hsa_p"] for r in factorial_rows])
    for row, qa, qh in zip(factorial_rows, add_q_all, hsa_q_all):
        row["additivity_bh_q_all13"] = round(qa, 6)
        row["monotonicity_hsa_bh_q_all13"] = round(qh, 6)

    mek9_rows = [r for r in factorial_rows if r["is_primary_9line_mek"]]
    mek9_q = bh_fdr([r["additivity_p"] for r in mek9_rows])
    for row, qm in zip(mek9_rows, mek9_q):
        row["mek_9line_additivity_bh_q"] = round(qm, 6)

    # 2. Cross-decoder double-OOD degradation: dong decoder + small molecules
    # Report BOTH exact raw p-values AND BH-FDR q-values across all 9 stimulated arms on dEff, dExh, dPDCD1, dGZMB (df=9)
    dong = json.loads((runs_dir / "dong_direct_ood_perturbations.json").read_text(encoding="utf-8"))["records"]
    dong_by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dong:
        dong_by_cond[r["condition"]].append(r)

    def _dong_profile_means(recs: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
        by_c: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            by_c[int(r["cell_idx"])].append(r)
        out = {}
        for ci, lst in sorted(by_c.items()):
            out[ci] = {
                "eff": float(np.mean([x["eff_sum"] for x in lst])),
                "exh": float(np.mean([x["exh_sum"] for x in lst])),
                "pdcd1": float(np.mean([x["genes"]["PDCD1"] for x in lst])),
                "gzmb": float(np.mean([x["genes"]["GZMB"] for x in lst])),
                "ratio": float(np.mean([x["eff_exh_ratio"] for x in lst])),
            }
        return out

    baseline_recs = dong_by_cond["Stim_IFNG+TNF"]
    base_pm = _dong_profile_means(baseline_recs)
    base_trunc_pct = round(100.0 * sum(1 for r in baseline_recs if r["truncated"]) / len(baseline_recs), 1)

    stim_arms = sorted(c for c in dong_by_cond if c.endswith("+Stim"))
    dong_rows: list[dict[str, Any]] = []
    for cond in stim_arms:
        recs = dong_by_cond[cond]
        arm_pm = _dong_profile_means(recs)
        cis = sorted(set(base_pm) & set(arm_pm))
        t_eff = paired_t_test([arm_pm[c]["eff"] for c in cis], [base_pm[c]["eff"] for c in cis])
        t_exh = paired_t_test([arm_pm[c]["exh"] for c in cis], [base_pm[c]["exh"] for c in cis])
        t_pdcd1 = paired_t_test([arm_pm[c]["pdcd1"] for c in cis], [base_pm[c]["pdcd1"] for c in cis])
        t_gzmb = paired_t_test([arm_pm[c]["gzmb"] for c in cis], [base_pm[c]["gzmb"] for c in cis])

        trunc_pct = 100.0 * sum(1 for r in recs if r["truncated"]) / len(recs)
        eff_m = float(np.mean([arm_pm[c]["eff"] for c in cis]))
        exh_m = float(np.mean([arm_pm[c]["exh"] for c in cis]))
        dong_rows.append({
            "condition": cond,
            "n_obs": len(recs),
            "n_profiles": len(cis),
            "df": len(cis) - 1,
            "truncation_pct": round(trunc_pct, 1),
            "mean_gen_tokens": round(float(np.mean([r["gen_tokens"] for r in recs])), 1),
            "eff_mean": round(eff_m, 4),
            "exh_mean": round(exh_m, 4),
            "mean_eff_exh_ratio": round(float(np.mean([arm_pm[c]["ratio"] for c in cis])), 3),
            "ratio_of_means_eff_to_exh": round(eff_m / max(1e-9, exh_m), 3),
            "dEff": round(float(t_eff["mean_diff"]), 4),
            "dEff_t": round(float(t_eff["t"]), 3),
            "dEff_p_raw": round(float(t_eff["p"]), 6),
            "dExh": round(float(t_exh["mean_diff"]), 4),
            "dExh_t": round(float(t_exh["t"]), 3),
            "dExh_p_raw": round(float(t_exh["p"]), 6),
            "dPDCD1": round(float(t_pdcd1["mean_diff"]), 4),
            "dPDCD1_t": round(float(t_pdcd1["t"]), 3),
            "dPDCD1_p_raw": round(float(t_pdcd1["p"]), 6),
            "dGZMB": round(float(t_gzmb["mean_diff"]), 4),
            "dGZMB_t": round(float(t_gzmb["t"]), 3),
            "dGZMB_p_raw": round(float(t_gzmb["p"]), 6),
        })

    for metric in ("dEff", "dExh", "dPDCD1", "dGZMB"):
        qs = bh_fdr([r[f"{metric}_p_raw"] for r in dong_rows])
        for row, q in zip(dong_rows, qs):
            row[f"{metric}_q_bh"] = round(q, 6)

    # Also summarize the 2 unstimulated dong arms (Binimetinib_0.25uM, Trametinib_0.25uM)
    dong_unstim = []
    for cond in sorted(c for c in dong_by_cond if c not in stim_arms and c != "Stim_IFNG+TNF"):
        recs = dong_by_cond[cond]
        dong_unstim.append({
            "condition": cond,
            "n_obs": len(recs),
            "truncation_pct": round(100.0 * sum(1 for r in recs if r["truncated"]) / len(recs), 1),
            "mean_gen_tokens": round(float(np.mean([r["gen_tokens"] for r in recs])), 1),
            "eff_mean": round(float(np.mean([r["eff_sum"] for r in recs])), 4),
            "exh_mean": round(float(np.mean([r["exh_sum"] for r in recs])), 4),
        })

    # R13 Part 2 dong regime instability
    r13_p2 = json.loads((runs_dir / "tahoe_r13_decoding_ablation.json").read_text(encoding="utf-8"))["part2_records"]
    p2_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in r13_p2:
        p2_groups[(r["regime"], r["condition"])].append(r)
    r13_dong_rows = []
    for (reg, cond), recs in sorted(p2_groups.items()):
        eff = float(np.mean([r["eff_sum"] for r in recs]))
        exh = float(np.mean([r["exh_sum"] for r in recs]))
        ratio_of_means = eff / max(1e-9, exh)
        mean_of_ratios = float(np.mean([r["eff_sum"] / max(0.25, r["exh_sum"]) for r in recs]))
        r13_dong_rows.append({
            "regime": reg,
            "condition": cond,
            "n_obs": len(recs),
            "truncation_pct": round(100.0 * sum(1 for r in recs if r["truncated"]) / len(recs), 1),
            "mean_gen_tokens": round(float(np.mean([r["gen_tokens"] for r in recs])), 1),
            "mean_dup_tok_pct": round(float(np.mean([r["diag"]["duplicate_token_pct"] for r in recs])), 2),
            "eff_mean": round(eff, 4),
            "exh_mean": round(exh, 4),
            "mean_eff_exh_ratio": round(mean_of_ratios, 3),
            "ratio_of_means_eff_to_exh": round(ratio_of_means, 3),
        })

    # 3. Multi-turn autoregressive rollout structural audit (v1..v4)
    rollout_files = [
        ("v1", "rollout_v1.json"),
        ("v2", "rollout_v2.json"),
        ("v3", "rollout_v3.json"),
        ("v4_pb20", "rollout_v4_pb20.json"),
    ]
    rollout_versions: list[dict[str, Any]] = []
    total_skipped = 0
    skipped_in_untreated = 0
    total_tumor_turns = 0
    total_tumor_executed = 0
    cd274_gate_fires = 0
    cd274_gate_fires_executed = 0

    for ver, fname in rollout_files:
        d = json.loads((runs_dir / fname).read_text(encoding="utf-8"))
        trajs = d["trajectories"]
        tumor_turns = 0
        tcell_turns = 0
        tumor_exec = 0
        tcell_exec = 0
        tumor_trunc = 0
        tcell_trunc = 0
        ver_skipped = 0
        ver_cd274_ge_005 = 0
        ver_cd274_ge_005_exec = 0
        tumor_toks = []
        tcell_toks = []

        for t in trajs:
            is_untreated = "Untreated" in t["arm"]
            for step in t["history"]:
                tu = step["tumor"]
                tc = step["tcell"]
                tumor_turns += 1
                tcell_turns += 1
                total_tumor_turns += 1

                cd274_val = float(tu.get("tracked_lfc", {}).get("CD274", 0.0))
                fired = cd274_val >= 0.05
                if fired:
                    ver_cd274_ge_005 += 1
                    cd274_gate_fires += 1

                if tu.get("gen_tokens", 0) > 0:
                    tumor_exec += 1
                    total_tumor_executed += 1
                    tumor_toks.append(int(tu["gen_tokens"]))
                    if fired:
                        ver_cd274_ge_005_exec += 1
                        cd274_gate_fires_executed += 1
                    if tu.get("truncated"):
                        tumor_trunc += 1
                else:
                    ver_skipped += 1
                    total_skipped += 1
                    if is_untreated:
                        skipped_in_untreated += 1

                if tc.get("gen_tokens", 0) > 0:
                    tcell_exec += 1
                    tcell_toks.append(int(tc["gen_tokens"]))
                    if tc.get("truncated"):
                        tcell_trunc += 1
                else:
                    ver_skipped += 1
                    total_skipped += 1
                    if is_untreated:
                        skipped_in_untreated += 1

        rollout_versions.append({
            "version": ver,
            "n_trajectories": len(trajs),
            "scheduled_slots": tumor_turns + tcell_turns,
            "executed_generations": tumor_exec + tcell_exec,
            "tumor_executed_turns": tumor_exec,
            "tcell_executed_turns": tcell_exec,
            "skipped_zero_token_turns": ver_skipped,
            "tumor_logged_trunc_count": tumor_trunc,
            "tumor_trunc_pct_of_executed": round(100.0 * tumor_trunc / max(1, tumor_exec), 2),
            "tumor_trunc_pct_of_scheduled": round(100.0 * tumor_trunc / max(1, tumor_turns), 2),
            "tcell_logged_trunc_count": tcell_trunc,
            "tcell_trunc_pct_of_executed": round(100.0 * tcell_trunc / max(1, tcell_exec), 2),
            "tcell_trunc_pct_of_scheduled": round(100.0 * tcell_trunc / max(1, tcell_turns), 2),
            "tumor_max_tokens": max(tumor_toks) if tumor_toks else 0,
            "tcell_max_tokens": max(tcell_toks) if tcell_toks else 0,
            "cd274_gate_ge_0p05_count": ver_cd274_ge_005,
            "cd274_gate_ge_0p05_pct": round(100.0 * ver_cd274_ge_005 / max(1, tumor_turns), 2),
            "cd274_gate_ge_0p05_executed_count": ver_cd274_ge_005_exec,
            "cd274_gate_ge_0p05_pct_of_executed": round(100.0 * ver_cd274_ge_005_exec / max(1, tumor_exec), 2),
        })

    # Rollout v4 cross-line non-replication audit (df=4 paired on pair_idx vs matched Untreated)
    v4 = json.loads((runs_dir / "rollout_v4_pb20.json").read_text(encoding="utf-8"))["trajectories"]
    v4_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in v4:
        v4_by_arm[t["arm"]].append(t)

    def _v4_pair_means(trajs: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
        by_p: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for t in trajs:
            by_p[int(t["pair_idx"])].append(t)
        out = {}
        for pi, lst in sorted(by_p.items()):
            # Turn 3 (index 2) endpoint metrics — recompute unweighted 4-gene tumor probe score directly from tracked_lfc
            out[pi] = {
                "t3_tumor_score": float(
                    np.mean([_probe_score_unweighted(x["history"][-1]["tumor"]["tracked_lfc"]) for x in lst])
                ),
                "t3_eff": float(np.mean([x["history"][-1]["tcell"]["effector_score"] for x in lst])),
                "t3_exh": float(np.mean([x["history"][-1]["tcell"]["exhaustion_score"] for x in lst])),
                "t3_ratio": float(np.mean([x["history"][-1]["tcell"]["eff_exh_ratio"] for x in lst])),
            }
        return out

    v4_comparisons = []
    for arm, unt_arm in [
        ("Hs766T_Binimetinib_0.25uM", "Hs766T_Untreated"),
        ("LOX_IMVI_Binimetinib_0.25uM", "LOX_IMVI_Untreated"),
        ("LOX_IMVI_Dabrafenib_0.25uM", "LOX_IMVI_Untreated"),
        ("LOX_IMVI_Trametinib_0.25uM", "LOX_IMVI_Untreated"),
    ]:
        pm_a = _v4_pair_means(v4_by_arm[arm])
        pm_u = _v4_pair_means(v4_by_arm[unt_arm])
        pis = sorted(set(pm_a) & set(pm_u))
        t_eff = paired_t_test([pm_a[p]["t3_eff"] for p in pis], [pm_u[p]["t3_eff"] for p in pis])
        t_ratio = paired_t_test([pm_a[p]["t3_ratio"] for p in pis], [pm_u[p]["t3_ratio"] for p in pis])
        t_tum = paired_t_test([pm_a[p]["t3_tumor_score"] for p in pis], [pm_u[p]["t3_tumor_score"] for p in pis])
        v4_comparisons.append({
            "arm": arm,
            "baseline_arm": unt_arm,
            "n_pairs": len(pis),
            "df": len(pis) - 1,
            "delta_t3_tumor_score": round(float(t_tum["mean_diff"]), 4),
            "t3_tumor_score_p": round(float(t_tum["p"]), 5),
            "delta_t3_eff": round(float(t_eff["mean_diff"]), 4),
            "t3_eff_p": round(float(t_eff["p"]), 5),
            "delta_t3_ratio": round(float(t_ratio["mean_diff"]), 4),
            "t3_ratio_p": round(float(t_ratio["p"]), 5),
        })

    return {
        "tahoe_pb20_double_ood_factorials": {
            "n_factorial_arms": len(factorial_rows),
            "n_pb20_lines": len(set(r["cell_line"] for r in factorial_rows)),
            "n_super_additive_bh_q_lt_0p05_all13": sum(
                1 for r in factorial_rows if r["additivity_residual"] > 0 and r["additivity_bh_q_all13"] < 0.05
            ),
            "n_super_additive_bh_q_lt_0p05_mek9": sum(
                1 for r in mek9_rows if r["additivity_residual"] > 0 and r["mek_9line_additivity_bh_q"] < 0.05
            ),
            "n_fail_monotonicity_hsa": sum(1 for r in factorial_rows if r["monotonicity_hsa_delta"] < 0),
            "arms": factorial_rows,
        },
        "dong_cross_decoder_ood_screen": {
            "n_total_records": len(dong),
            "baseline_condition": "Stim_IFNG+TNF",
            "baseline_truncation_pct": base_trunc_pct,
            "n_stimulated_arms": len(dong_rows),
            "truncation_pct_min": min(r["truncation_pct"] for r in dong_rows),
            "truncation_pct_max": max(r["truncation_pct"] for r in dong_rows),
            "dEff_nominal_p_lt_0p05_count": sum(1 for r in dong_rows if r["dEff_p_raw"] < 0.05),
            "dEff_bh_q_lt_0p05_count": sum(1 for r in dong_rows if r["dEff_q_bh"] < 0.05),
            "dExh_nominal_p_lt_0p05_count": sum(1 for r in dong_rows if r["dExh_p_raw"] < 0.05),
            "dExh_bh_q_lt_0p05_count": sum(1 for r in dong_rows if r["dExh_q_bh"] < 0.05),
            "dPDCD1_nominal_p_lt_0p05_count": sum(1 for r in dong_rows if r["dPDCD1_p_raw"] < 0.05),
            "dPDCD1_bh_q_lt_0p05_count": sum(1 for r in dong_rows if r["dPDCD1_q_bh"] < 0.05),
            "dGZMB_nominal_p_lt_0p05_count": sum(1 for r in dong_rows if r["dGZMB_p_raw"] < 0.05),
            "dGZMB_bh_q_lt_0p05_count": sum(1 for r in dong_rows if r["dGZMB_q_bh"] < 0.05),
            "stimulated_arms": dong_rows,
            "unstimulated_arms": dong_unstim,
            "r13_part2_regime_instability": r13_dong_rows,
        },
        "rollout_structural_audit": {
            "total_skipped_zero_token_turns": total_skipped,
            "skipped_in_untreated_arms": skipped_in_untreated,
            "total_tumor_turns": total_tumor_turns,
            "total_tumor_executed_turns": total_tumor_executed,
            "cd274_gate_fires_count": cd274_gate_fires,
            "cd274_gate_fires_pct": round(100.0 * cd274_gate_fires / max(1, total_tumor_turns), 2),
            "cd274_gate_fires_executed_count": cd274_gate_fires_executed,
            "cd274_gate_fires_pct_of_executed": round(100.0 * cd274_gate_fires_executed / max(1, total_tumor_executed), 2),
            "template_violation_note": "Turns 2-3 feed predicted states with 'Source == Mean Global prediction', outside CellGemma's single-turn experimental prompt distribution.",
            "by_version": rollout_versions,
            "v4_pb20_paired_turn3_audit": {
                "n_arms_tested": len(v4_comparisons),
                "n_significant_ratio_p_lt_0p05": sum(1 for x in v4_comparisons if x["t3_ratio_p"] < 0.05),
                "n_significant_eff_p_lt_0p05": sum(1 for x in v4_comparisons if x["t3_eff_p"] < 0.05),
                "arms": v4_comparisons,
            },
        },
    }
