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


def run_decoding_audit(repo_root: Path) -> dict[str, Any]:
    runs_dir = repo_root / "data" / "raw" / "runs"
    gt_dir = repo_root / "data" / "raw" / "ground_truth"

    # 1. Per-round token distributions & silent max_model_len=8192 truncation bug
    round_files = [
        ("R01", "tahoe_r01_a549_screen.json", "PB20", 4096),
        ("R02", "tahoe_r02_dose_lovo.json", "PB20", 4096),
        ("R03", "tahoe_r03_factorial_a549_lovo.json", "PB20", 4096),
        ("R04", "tahoe_r04_sc_colo205.json", "SC", 4096),
        ("R05", "tahoe_r05_lowdose.json", "PB20+SC", 4096),
        ("R06", "tahoe_r06_sc_ht29.json", "SC", 4096),
        ("R07", "tahoe_r07_multi_moa.json", "PB20+SC", 4096),
        ("R08", "tahoe_r08_sc_hs766t_loximvi.json", "SC", 4096),
        ("R09", "tahoe_r09_dynamic_range_extremes.json", "PB20+SC", 4096),
        ("R10", "tahoe_r10_pb20_revalidation.json", "PB20", 4096),
        ("R11", "tahoe_r11_pb20_expansion.json", "PB20", 4096),
        ("R12", "tahoe_r12_8192tok_audit.json", "PB20", 8192),
        ("R13_P1", "tahoe_r13_decoding_ablation.json", "PB20", 4096),
    ]

    per_round_tokens: list[dict[str, Any]] = []
    for rtag, fname, input_mode, cap in round_files:
        d = json.loads((runs_dir / fname).read_text(encoding="utf-8"))
        if "stage_a" in d:
            recs = d["stage_a"]["records"] + d["stage_b"]["records"]
        elif "part1_records" in d:
            recs = d["part1_records"]
        else:
            recs = d["records"]

        n = len(recs)
        toks = [int(r["gen_tokens"]) for r in recs if r.get("gen_tokens") is not None]
        truncs = [bool(r["truncated"]) for r in recs if "truncated" in r]
        ge_3000 = sum(1 for t in toks if t >= 3000)
        ge_4000 = sum(1 for t in toks if t >= 4000)
        tok_stats = summarize_array(toks) if toks else None
        per_round_tokens.append({
            "round": rtag,
            "input_mode": input_mode,
            "max_new_tokens_cap": cap,
            "n_records": n,
            "n_with_gen_tokens": len(toks),
            "logged_truncated_count": sum(truncs) if truncs else None,
            "logged_truncated_pct": round(100.0 * sum(truncs) / len(truncs), 2) if truncs else None,
            "ge_3000_tok_count": ge_3000 if toks else None,
            "ge_3000_tok_pct": round(100.0 * ge_3000 / len(toks), 2) if toks else None,
            "ge_4000_tok_count": ge_4000 if toks else None,
            "token_min": int(tok_stats["min"]) if tok_stats else None,
            "token_median": round(tok_stats["median"], 1) if tok_stats else None,
            "token_p95": round(tok_stats["p95"], 1) if tok_stats else None,
            "token_max": int(tok_stats["max"]) if tok_stats else None,
        })

    # 2. R12 bimodal runaway & R10 (4096) vs R12 (8192) paired drift
    r10 = json.loads((runs_dir / "tahoe_r10_pb20_revalidation.json").read_text(encoding="utf-8"))["records"]
    r12 = json.loads((runs_dir / "tahoe_r12_8192tok_audit.json").read_text(encoding="utf-8"))["records"]

    r12_clean = [r for r in r12 if not r.get("truncated") and r["gen_tokens"] < 7000]
    r12_ceiling = [r for r in r12 if r["gen_tokens"] >= 7000]
    r12_clean_toks = [r["gen_tokens"] for r in r12_clean]
    r12_ceil_toks = [r["gen_tokens"] for r in r12_ceiling]

    # Paired comparison R10 vs R12 by (cell_line, label) matched on (cell_idx, seed)
    r10_by_key = {(r["cell_line"], r["label"], r["cell_idx"], r["seed"]): r for r in r10}
    r12_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in r12:
        r12_groups[(r["cell_line"], r["label"])].append(r)

    r10_vs_r12_arms: list[dict[str, Any]] = []
    for (line, label), recs12 in sorted(r12_groups.items()):
        # Match on (cell_idx, seed); fallback to cell_idx order if seeds differ
        pairs = []
        for r in recs12:
            k = (line, label, r["cell_idx"], r["seed"])
            if k in r10_by_key:
                pairs.append((r10_by_key[k], r))
        if not pairs:
            r10_arm = [x for x in r10 if x["cell_line"] == line and x["label"] == label]
            r10_by_ci = defaultdict(list)
            r12_by_ci = defaultdict(list)
            for x in r10_arm:
                r10_by_ci[x["cell_idx"]].append(x)
            for x in recs12:
                r12_by_ci[x["cell_idx"]].append(x)
            for ci in sorted(set(r10_by_ci) & set(r12_by_ci)):
                for a, b in zip(r10_by_ci[ci], r12_by_ci[ci]):
                    pairs.append((a, b))

        r10_scores = [_probe_score_unweighted(a["genes"]) for a, _ in pairs]
        r12_scores = [_probe_score_unweighted(b["genes"]) for _, b in pairs]
        r10_stored = [float(a["immune_score"]) for a, _ in pairs]
        r12_stored = [float(b["immune_score"]) for _, b in pairs]
        r10_b2m = [float(a["genes"]["B2M"]) for a, _ in pairs]
        r12_b2m = [float(b["genes"]["B2M"]) for _, b in pairs]
        r10_ppp = [float(a["genes"]["PPP1R15A"]) for a, _ in pairs]
        r12_ppp = [float(b["genes"]["PPP1R15A"]) for _, b in pairs]

        clean_b = [b for _, b in pairs if not b.get("truncated") and b["gen_tokens"] < 7000]
        ceil_b = [b for _, b in pairs if b["gen_tokens"] >= 7000]
        pt_unw = paired_t_test(r12_scores, r10_scores)
        pt_stored = paired_t_test(r12_stored, r10_stored)

        r10_vs_r12_arms.append({
            "cell_line": line,
            "label": label,
            "n_pairs": len(pairs),
            "r10_trunc_pct": round(100.0 * sum(1 for a, _ in pairs if a.get("truncated")) / len(pairs), 1),
            "r12_ceiling_count": len(ceil_b),
            "r12_ceiling_pct": round(100.0 * len(ceil_b) / len(pairs), 1),
            "r12_clean_count": len(clean_b),
            "r10_probe_score_mean": round(float(np.mean(r10_scores)), 4),
            "r12_probe_score_mean": round(float(np.mean(r12_scores)), 4),
            "delta_probe_score": round(float(pt_unw["mean_diff"]), 4),
            "probe_score_p": round(float(pt_unw["p"]), 6),
            "r10_stored_score_mean": round(float(np.mean(r10_stored)), 4),
            "r12_stored_score_mean": round(float(np.mean(r12_stored)), 4),
            "delta_stored_score": round(float(pt_stored["mean_diff"]), 4),
            "stored_score_p": round(float(pt_stored["p"]), 6),
            "r12_clean_stored_score_mean": round(float(np.mean([x["immune_score"] for x in clean_b])), 4) if clean_b else None,
            "r12_ceiling_stored_score_mean": round(float(np.mean([x["immune_score"] for x in ceil_b])), 4) if ceil_b else None,
            "r10_B2M_mean": round(float(np.mean(r10_b2m)), 4),
            "r12_B2M_mean": round(float(np.mean(r12_b2m)), 4),
            "r10_PPP1R15A_mean": round(float(np.mean(r10_ppp)), 4),
            "r12_PPP1R15A_mean": round(float(np.mean(r12_ppp)), 4),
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

    exact_1024_loop_count = 0
    exact_1024_by_regime: dict[str, int] = defaultdict(int)
    for r in p1:
        diag = r["diag"]
        if diag["n_raw_up"] == 1024 and diag["n_raw_down"] == 1024:
            exact_1024_loop_count += 1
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
        raw_sc = float(np.mean([r["raw_immune_score"] for r in recs]))
        dedup_sc = float(np.mean([r["dedup_immune_score"] for r in recs]))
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
            "raw_score_mean": round(raw_sc, 4),
            "dedup_score_mean": round(dedup_sc, 4),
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
        r13_regime_summary.append({
            "regime": reg,
            "temperature": recs[0]["temperature"],
            "repetition_penalty": recs[0]["repetition_penalty"],
            "n_obs": len(recs),
            "truncation_pct": round(100.0 * sum(1 for r in recs if r["truncated"]) / len(recs), 1),
            "mean_gen_tokens": round(float(np.mean([r["gen_tokens"] for r in recs])), 1),
            "mean_dup_tok_pct": round(float(np.mean([r["diag"]["duplicate_token_pct"] for r in recs])), 2),
            "mean_sign_conflict_genes": round(float(np.mean([r["diag"]["sign_conflict_genes"] for r in recs])), 1),
            "exact_1024_1024_loop_count": exact_1024_by_regime.get(reg, 0),
        })

    return {
        "per_round_token_audit": per_round_tokens,
        "silent_truncation_bug_highlights": {
            "R03_n_total": next(x["n_records"] for x in per_round_tokens if x["round"] == "R03"),
            "R03_ge_3000_tok_count": next(x["ge_3000_tok_count"] for x in per_round_tokens if x["round"] == "R03"),
            "R03_token_max": next(x["token_max"] for x in per_round_tokens if x["round"] == "R03"),
            "R03_logged_truncated_count": next(x["logged_truncated_count"] for x in per_round_tokens if x["round"] == "R03"),
            "mechanism": "Under max_model_len=8192 with ~4,133-token input prompts, vLLM stops at the 8,192 total context ceiling (~4,059 generated tokens) rather than max_new_tokens=4096, so checking len(tokens) >= max_new_tokens falsely logs truncated=False.",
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
            "exact_1024_1024_alternating_loop_count": exact_1024_loop_count,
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
