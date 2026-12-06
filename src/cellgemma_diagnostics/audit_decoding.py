"""Audit 2: Autoregressive runaway, silent truncation logging bug, R12 cap drift, and R13 decoding/dedup ablation."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .stats import paired_t_test, pearson_r, spearman_rho, summarize_array


def _probe_score_unweighted(g: dict[str, float]) -> float:
    return (
        float(g.get("B2M", 0.0))
        + float(g.get("HLA-A", 0.0))
        + float(g.get("HLA-B", 0.0))
        + float(g.get("HLA-C", 0.0))
        - max(0.0, float(g.get("CD274", 0.0)))
    )


def _summarize_token_slice(
    round_label: str,
    input_mode: str,
    cap: int,
    recs: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(recs)
    toks = [int(r["gen_tokens"]) for r in recs if r.get("gen_tokens") is not None]
    truncs = [bool(r["truncated"]) for r in recs if "truncated" in r]
    ge_3000 = sum(1 for t in toks if t >= 3000)
    ge_4000 = sum(1 for t in toks if t >= 4000)
    # Runs hitting near the 8192 context ceiling (~3900-4095 gen tokens) yet logged truncated=False
    if toks and truncs and cap == 4096:
        not_trunc_ge_3900 = sum(
            1 for r in recs
            if r.get("gen_tokens") is not None and not r.get("truncated") and int(r["gen_tokens"]) >= 3900
        )
    else:
        not_trunc_ge_3900 = None
    tok_stats = summarize_array(toks) if toks else None
    return {
        "round": round_label,
        "input_mode": input_mode,
        "max_new_tokens_cap": cap,
        "n_records": n,
        "n_with_gen_tokens": len(toks),
        "logged_truncated_count": sum(truncs) if truncs else None,
        "logged_truncated_pct": round(100.0 * sum(truncs) / len(truncs), 2) if truncs else None,
        "ge_3000_tok_count": ge_3000 if toks else None,
        "ge_3000_tok_pct": round(100.0 * ge_3000 / len(toks), 2) if toks else None,
        "ge_4000_tok_count": ge_4000 if toks else None,
        "not_truncated_ge_3900_count": not_trunc_ge_3900,
        "token_min": int(tok_stats["min"]) if tok_stats else None,
        "token_median": round(tok_stats["median"], 1) if tok_stats else None,
        "token_p95": round(tok_stats["p95"], 1) if tok_stats else None,
        "token_max": int(tok_stats["max"]) if tok_stats else None,
    }


def run_decoding_audit(repo_root: Path) -> dict[str, Any]:
    runs_dir = repo_root / "data" / "raw" / "runs"
    gt_dir = repo_root / "data" / "raw" / "ground_truth"

    # 1. Per-round token distributions & silent max_model_len=8192 truncation bug
    # Derive max_new_tokens_cap dynamically from stage metadata / per-record max_new_tokens / top-level field
    round_specs = [
        ("R01", "tahoe_r01_a549_screen.json", "PB20"),
        ("R02", "tahoe_r02_dose_lovo.json", "PB20"),
        ("R03", "tahoe_r03_factorial_a549_lovo.json", "PB20"),
        ("R04", "tahoe_r04_sc_colo205.json", "SC"),
        ("R05", "tahoe_r05_lowdose.json", "PB20+SC"),
        ("R06", "tahoe_r06_sc_ht29.json", "SC"),
        ("R07", "tahoe_r07_multi_moa.json", "PB20+SC"),
        ("R08", "tahoe_r08_sc_hs766t_loximvi.json", "SC"),
        ("R09", "tahoe_r09_dynamic_range_extremes.json", "PB20+SC"),
        ("R10", "tahoe_r10_pb20_revalidation.json", "PB20"),
        ("R11", "tahoe_r11_pb20_expansion.json", "PB20"),
        ("R12", "tahoe_r12_8192tok_audit.json", "PB20"),
        ("R13_P1", "tahoe_r13_decoding_ablation.json", "PB20"),
    ]

    per_round_tokens: list[dict[str, Any]] = []
    for rtag, fname, input_mode in round_specs:
        d = json.loads((runs_dir / fname).read_text(encoding="utf-8"))
        if "stage_a" in d and "stage_b" in d:
            for st_key, st_label in (("stage_a", "R01_stage_a"), ("stage_b", "R01_stage_b")):
                recs = d[st_key]["records"]
                cap = int(d[st_key].get("info", {}).get("max_new_tokens") or max(int(r["gen_tokens"]) for r in recs))
                per_round_tokens.append(_summarize_token_slice(st_label, input_mode, cap, recs))
        elif "part1_records" in d:
            recs = d["part1_records"]
            cap = int(max(int(r["gen_tokens"]) for r in recs))
            per_round_tokens.append(_summarize_token_slice(rtag, input_mode, cap, recs))
        else:
            recs = d["records"]
            rec_caps = sorted({int(r["max_new_tokens"]) for r in recs if r.get("max_new_tokens") is not None})
            if len(rec_caps) > 1:
                for cap in rec_caps:
                    sub = [r for r in recs if int(r["max_new_tokens"]) == cap]
                    per_round_tokens.append(_summarize_token_slice(f"{rtag}_{cap}", input_mode, cap, sub))
            else:
                cap = rec_caps[0] if rec_caps else int(d["max_new_tokens"])
                per_round_tokens.append(_summarize_token_slice(rtag, input_mode, cap, recs))

    partial_silent_rounds = {
        x["round"]: x["not_truncated_ge_3900_count"]
        for x in per_round_tokens
        if x["not_truncated_ge_3900_count"] is not None and x["not_truncated_ge_3900_count"] > 0
    }

    # 2. R12 bimodal runaway & R10 (4096) vs R12 (8192) paired drift
    # Aggregate across seeds per cell_idx before paired t-test (n_profiles = 10, df = 9) to avoid seed pseudoreplication.
    r10 = json.loads((runs_dir / "tahoe_r10_pb20_revalidation.json").read_text(encoding="utf-8"))["records"]
    r12 = json.loads((runs_dir / "tahoe_r12_8192tok_audit.json").read_text(encoding="utf-8"))["records"]

    r12_clean = [r for r in r12 if not r.get("truncated") and r["gen_tokens"] < 7000]
    r12_ceiling = [r for r in r12 if r["gen_tokens"] >= 7000]
    r12_clean_toks = [r["gen_tokens"] for r in r12_clean]
    r12_ceil_toks = [r["gen_tokens"] for r in r12_ceiling]

    r10_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in r10:
        r10_groups[(r["cell_line"], r["label"])].append(r)

    r12_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in r12:
        r12_groups[(r["cell_line"], r["label"])].append(r)

    r10_vs_r12_arms: list[dict[str, Any]] = []
    for (line, label), recs12 in sorted(r12_groups.items()):
        recs10 = r10_groups[(line, label)]
        by_ci_10: dict[int, list[dict[str, Any]]] = defaultdict(list)
        by_ci_12: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in recs10:
            by_ci_10[int(r["cell_idx"])].append(r)
        for r in recs12:
            by_ci_12[int(r["cell_idx"])].append(r)
        shared_cis = sorted(set(by_ci_10) & set(by_ci_12))

        r10_prof_unw = [float(np.mean([_probe_score_unweighted(x["genes"]) for x in by_ci_10[ci]])) for ci in shared_cis]
        r12_prof_unw = [float(np.mean([_probe_score_unweighted(x["genes"]) for x in by_ci_12[ci]])) for ci in shared_cis]
        r10_prof_b2m = [float(np.mean([float(x["genes"]["B2M"]) for x in by_ci_10[ci]])) for ci in shared_cis]
        r12_prof_b2m = [float(np.mean([float(x["genes"]["B2M"]) for x in by_ci_12[ci]])) for ci in shared_cis]
        r10_prof_ppp = [float(np.mean([float(x["genes"]["PPP1R15A"]) for x in by_ci_10[ci]])) for ci in shared_cis]
        r12_prof_ppp = [float(np.mean([float(x["genes"]["PPP1R15A"]) for x in by_ci_12[ci]])) for ci in shared_cis]

        clean_b = [b for b in recs12 if not b.get("truncated") and b["gen_tokens"] < 7000]
        ceil_b = [b for b in recs12 if b["gen_tokens"] >= 7000]
        pt_unw = paired_t_test(r12_prof_unw, r10_prof_unw)

        r10_vs_r12_arms.append({
            "cell_line": line,
            "label": label,
            "n_obs": len(recs12),
            "n_profiles": len(shared_cis),
            "df": int(pt_unw["df"]),
            "r10_trunc_pct": round(100.0 * sum(1 for a in recs10 if a.get("truncated")) / len(recs10), 1),
            "r12_ceiling_count": len(ceil_b),
            "r12_ceiling_pct": round(100.0 * len(ceil_b) / len(recs12), 1),
            "r12_clean_count": len(clean_b),
            "r10_probe_score_mean": round(float(np.mean(r10_prof_unw)), 4),
            "r12_probe_score_mean": round(float(np.mean(r12_prof_unw)), 4),
            "delta_probe_score": round(float(pt_unw["mean_diff"]), 4),
            "probe_score_t": round(float(pt_unw["t"]), 3),
            "probe_score_p": round(float(pt_unw["p"]), 6),
            "r12_clean_probe_score_mean": (
                round(float(np.mean([_probe_score_unweighted(x["genes"]) for x in clean_b])), 4) if clean_b else None
            ),
            "r12_ceiling_probe_score_mean": (
                round(float(np.mean([_probe_score_unweighted(x["genes"]) for x in ceil_b])), 4) if ceil_b else None
            ),
            "r10_B2M_mean": round(float(np.mean(r10_prof_b2m)), 4),
            "r12_B2M_mean": round(float(np.mean(r12_prof_b2m)), 4),
            "r10_PPP1R15A_mean": round(float(np.mean(r10_prof_ppp)), 4),
            "r12_PPP1R15A_mean": round(float(np.mean(r12_prof_ppp)), 4),
        })

    # 3. Round 13 Part 1 (tahoe sampling & deduplication ablation)
    r13 = json.loads((runs_dir / "tahoe_r13_decoding_ablation.json").read_text(encoding="utf-8"))
    p1 = r13["part1_records"]

    # Ground truth 11-gene vector for COLO205 + Afatinib 0.5 uM (mean across experimental replicate plates)
    gt_colo = json.loads((gt_dir / "tahoe_colo205_de_11gene.json").read_text(encoding="utf-8"))
    gt_afa_lists: dict[str, list[float]] = defaultdict(list)
    for rec in gt_colo["records"]:
        if rec["drug"] == "Afatinib" and abs(rec["concentration_uM"] - 0.5) < 0.05:
            gt_afa_lists[rec["gene_name"]].append(float(rec["log2FoldChange"]))
    gt_afa_11 = {g: float(np.mean(vs)) for g, vs in gt_afa_lists.items()}

    p1_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in p1:
        p1_groups[(r["regime"], r["cell_line"], r["label"])].append(r)

    r13_part1_arms: list[dict[str, Any]] = []
    r13_afatinib_accuracy: list[dict[str, Any]] = []
    r13_r0_ppp1r15a_shift: list[dict[str, Any]] = []

    exact_1024_count = 0
    exact_1024_by_regime: dict[str, int] = defaultdict(int)
    rp1_total = 0
    rp1_exact_1024 = 0
    rp_gt_1_total = 0
    rp_gt_1_exact_1024 = 0
    for r in p1:
        diag = r["diag"]
        is_1024 = diag["n_raw_up"] == 1024 and diag["n_raw_down"] == 1024
        if float(r["repetition_penalty"]) == 1.0:
            rp1_total += 1
            if is_1024:
                rp1_exact_1024 += 1
        else:
            rp_gt_1_total += 1
            if is_1024:
                rp_gt_1_exact_1024 += 1
        if is_1024:
            exact_1024_count += 1
            exact_1024_by_regime[r["regime"]] += 1

    for (regime, line, label), recs in sorted(p1_groups.items()):
        n = len(recs)
        trunc_pct = 100.0 * sum(1 for r in recs if r["truncated"]) / n
        mean_tok = float(np.mean([r["gen_tokens"] for r in recs]))
        mean_dup = float(np.mean([r["diag"]["duplicate_token_pct"] for r in recs]))
        mean_conf = float(np.mean([r["diag"]["sign_conflict_genes"] for r in recs]))
        mean_up = float(np.mean([r["diag"]["n_raw_up"] for r in recs]))
        mean_dn = float(np.mean([r["diag"]["n_raw_down"] for r in recs]))
        up_dn_ratio = mean_up / max(1e-9, mean_dn)
        raw_sc = float(np.mean([_probe_score_unweighted(r["raw_genes"]) for r in recs]))
        dedup_sc = float(np.mean([_probe_score_unweighted(r["dedup_genes"]) for r in recs]))
        raw_ppp = float(np.mean([r["raw_genes"]["PPP1R15A"] for r in recs]))
        dedup_ppp = float(np.mean([r["dedup_genes"]["PPP1R15A"] for r in recs]))
        raw_b2m = float(np.mean([r["raw_genes"]["B2M"] for r in recs]))
        dedup_b2m = float(np.mean([r["dedup_genes"]["B2M"] for r in recs]))

        arm_entry = {
            "regime": regime,
            "temperature": recs[0]["temperature"],
            "repetition_penalty": recs[0]["repetition_penalty"],
            "cell_line": line,
            "label": label,
            "n_obs": n,
            "truncation_pct": round(trunc_pct, 1),
            "mean_gen_tokens": round(mean_tok, 1),
            "mean_dup_tok_pct": round(mean_dup, 2),
            "mean_sign_conflict_genes": round(mean_conf, 1),
            "mean_raw_up": round(mean_up, 1),
            "mean_raw_down": round(mean_dn, 1),
            "up_to_down_ratio": round(up_dn_ratio, 3),
            "raw_probe_score_mean": round(raw_sc, 4),
            "dedup_probe_score_mean": round(dedup_sc, 4),
            "raw_B2M_mean": round(raw_b2m, 4),
            "dedup_B2M_mean": round(dedup_b2m, 4),
            "raw_PPP1R15A_mean": round(raw_ppp, 4),
            "dedup_PPP1R15A_mean": round(dedup_ppp, 4),
            "ppp1r15a_dedup_pct_change": round(100.0 * (dedup_ppp - raw_ppp) / max(1e-9, abs(raw_ppp)), 2),
        }
        r13_part1_arms.append(arm_entry)

        if regime == "R0_T0.7_rp1.00" and label == "Combo_Binimetinib+IFNG":
            r13_r0_ppp1r15a_shift.append({
                "cell_line": line,
                "label": label,
                "raw_PPP1R15A": round(raw_ppp, 4),
                "dedup_PPP1R15A": round(dedup_ppp, 4),
                "pct_change": round(100.0 * (dedup_ppp - raw_ppp) / max(1e-9, abs(raw_ppp)), 2),
            })

        if line == "COLO205" and label == "Afatinib_0.5uM":
            shared = sorted(gt_afa_11.keys())
            gt_vec = [gt_afa_11[g] for g in shared]
            raw_vec = [float(np.mean([r["raw_genes"][g] for r in recs])) for g in shared]
            dedup_vec = [float(np.mean([r["dedup_genes"][g] for r in recs])) for g in shared]
            r_raw = pearson_r(gt_vec, raw_vec)
            r_dedup = pearson_r(gt_vec, dedup_vec)
            rho_raw = spearman_rho(gt_vec, raw_vec)
            rho_dedup = spearman_rho(gt_vec, dedup_vec)
            r13_afatinib_accuracy.append({
                "regime": regime,
                "n_obs": n,
                "n_genes": len(shared),
                "truncation_pct": round(trunc_pct, 1),
                "mean_dup_tok_pct": round(mean_dup, 2),
                "raw_pearson_r": round(float(r_raw["r"]), 4),
                "dedup_pearson_r": round(float(r_dedup["r"]), 4),
                "delta_pearson_r": round(float(r_dedup["r"]) - float(r_raw["r"]), 4),
                "raw_spearman_rho": round(float(rho_raw["rho"]), 4),
                "dedup_spearman_rho": round(float(rho_dedup["rho"]), 4),
                "improved": bool(float(r_dedup["r"]) > float(r_raw["r"])),
            })

    # Regime-level rollups for R13 Part 1
    p1_by_regime: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in p1:
        p1_by_regime[r["regime"]].append(r)
    r13_regime_summary = []
    for reg, recs in sorted(p1_by_regime.items()):
        uniq_pct = float(
            np.mean([
                100.0 * r["diag"]["n_unique_genes"] / max(1, r["diag"]["n_valid_gene_tokens"])
                for r in recs
            ])
        )
        r13_regime_summary.append({
            "regime": reg,
            "temperature": recs[0]["temperature"],
            "repetition_penalty": recs[0]["repetition_penalty"],
            "n_obs": len(recs),
            "truncation_pct": round(100.0 * sum(1 for r in recs if r["truncated"]) / len(recs), 1),
            "mean_gen_tokens": round(float(np.mean([r["gen_tokens"] for r in recs])), 1),
            "mean_dup_tok_pct": round(float(np.mean([r["diag"]["duplicate_token_pct"] for r in recs])), 2),
            "mean_unique_gene_pct": round(uniq_pct, 2),
            "mean_sign_conflict_genes": round(float(np.mean([r["diag"]["sign_conflict_genes"] for r in recs])), 1),
            "exact_1024_1024_non_terminating_count": exact_1024_by_regime.get(reg, 0),
        })

    return {
        "per_round_token_audit": per_round_tokens,
        "silent_truncation_bug_highlights": {
            "R03_n_total": next(x["n_records"] for x in per_round_tokens if x["round"] == "R03"),
            "R03_ge_3000_tok_count": next(x["ge_3000_tok_count"] for x in per_round_tokens if x["round"] == "R03"),
            "R03_token_max": next(x["token_max"] for x in per_round_tokens if x["round"] == "R03"),
            "R03_logged_truncated_count": next(x["logged_truncated_count"] for x in per_round_tokens if x["round"] == "R03"),
            "not_truncated_ge_3900_by_round": partial_silent_rounds,
            "mechanism": (
                "Under max_model_len=8192 with ~4,133-token input prompts, vLLM stops at the 8,192 total "
                "context ceiling (~3,900-4,059 generated tokens) rather than max_new_tokens=4096, so checking "
                "gen_tokens >= max_new_tokens falsely logs truncated=False (affecting R02_4096, R03, R04-R08, "
                "and rollout_v3)."
            ),
        },
        "r12_8192tok_bimodal_audit": {
            "n_total": len(r12),
            "clean_completions_count": len(r12_clean),
            "clean_completions_pct": round(100.0 * len(r12_clean) / len(r12), 2),
            "clean_tokens": summarize_array(r12_clean_toks),
            "ceiling_hits_count": len(r12_ceiling),
            "ceiling_hits_pct": round(100.0 * len(r12_ceiling) / len(r12), 2),
            "ceiling_tokens": summarize_array(r12_ceil_toks),
            "r10_vs_r12_paired_arms": r10_vs_r12_arms,
        },
        "r13_decoding_and_dedup_ablation": {
            "n_part1_records": len(p1),
            "exact_1024_1024_all_regimes_count": exact_1024_count,
            "exact_1024_1024_all_regimes_pct": round(100.0 * exact_1024_count / len(p1), 1),
            "rp_1_exact_1024_1024_count": rp1_exact_1024,
            "rp_1_total": rp1_total,
            "rp_1_exact_1024_1024_pct": round(100.0 * rp1_exact_1024 / max(1, rp1_total), 1),
            "rp_gt_1_exact_1024_1024_count": rp_gt_1_exact_1024,
            "rp_gt_1_total": rp_gt_1_total,
            "rp_gt_1_exact_1024_1024_pct": round(100.0 * rp_gt_1_exact_1024 / max(1, rp_gt_1_total), 1),
            "exact_1024_1024_by_regime": dict(sorted(exact_1024_by_regime.items())),
            "regime_summary": r13_regime_summary,
            "per_arm_metrics": r13_part1_arms,
            "dedup_accuracy_scope": {
                "n_drugs": 1,
                "n_lines": 1,
                "n_genes": 11,
                "drug": "Afatinib_0.5uM",
                "cell_line": "COLO205",
                "regimes_improved": sum(1 for x in r13_afatinib_accuracy if x["improved"]),
                "regimes_tested": len(r13_afatinib_accuracy),
                "caveat": (
                    "First-occurrence deduplication accuracy was benchmarked on only 1 drug x 1 cell line "
                    "x 11 genes (COLO 205 + Afatinib 0.5 uM, potentially in-corpus). It improved 4/5 regimes "
                    "(regressing slightly on R2: 0.7400 -> 0.7371) while increasing predicted PPP1R15A "
                    "across all 3 R0 multi-perturbation arms; treat as evidence of decoder aggregation "
                    "sensitivity rather than a validated global fix."
                ),
            },
            "dedup_accuracy_colo205_afatinib": r13_afatinib_accuracy,
            "r0_combo_ppp1r15a_dedup_shift": r13_r0_ppp1r15a_shift,
        },
    }
