"""Generate 6 clean diagnostic PNG figures directly from results/diagnostics_report.json.

Strips all PNG metadata chunks (no software/host/author/path strings in image headers).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

C_BLUE = "#2563EB"
C_RED = "#DC2626"
C_AMBER = "#D97706"
C_TEAL = "#0D9488"
C_SLATE = "#475569"
C_PURPLE = "#7C3AED"
C_GRAY = "#94A3B8"


def _strip_png_text_chunks(png_path: Path) -> None:
    """Remove all tEXt, iTXt, and zTXt chunks from a PNG file to guarantee zero metadata leakage."""
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {png_path}"
    out = bytearray(data[:8])
    pos = 8
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if ctype not in (b"tEXt", b"iTXt", b"zTXt"):
            out.extend(data[pos:chunk_end])
        pos = chunk_end
    png_path.write_bytes(bytes(out))


def _save_clean(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)
    _strip_png_text_chunks(out_path)


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color=C_GRAY)
    ax.set_axisbelow(True)


def build_fig1(report: dict[str, Any], out_dir: Path) -> None:
    """Fig 1: Calibration & ranking collapse, mean_delta_global fallback, and twin-axis sign inversions."""
    cal = report["calibration"]
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4))
    fig.subplots_adjust(wspace=0.36)

    # Panel A: A549 Pooled PB20 (n=16) Measured vs Predicted B2M
    ax = axes[0]
    _style_ax(ax)
    rows = cal["across_perturbation_ranking"]["A549_pooled_PB20"]["rows"]
    x = [r["gt_B2M"] for r in rows]
    y = [r["pred_B2M"] for r in rows]
    colors = [
        C_RED if (r["gt_B2M"] < -0.4 and r["pred_B2M"] > 0)
        else (C_AMBER if r["round"] == "R09" else C_BLUE)
        for r in rows
    ]
    ax.scatter(x, y, c=colors, s=62, edgecolor="white", linewidth=0.7, zorder=4)
    ax.axhline(0.05768, color=C_SLATE, linestyle=":", linewidth=1.3, label="B2M mean_delta_global (+0.0577)")
    ax.axhline(0.0, color="#CBD5E1", linewidth=0.9)
    ax.axvline(0.0, color="#CBD5E1", linewidth=0.9)
    annotate_drugs = {"XRK3F2", "GSK1059615", "Tofacitinib", "Erdafitinib", "Panobinostat", "Binimetinib"}
    offsets = {
        "XRK3F2": (-42, 8),
        "GSK1059615": (-52, -14),
        "Tofacitinib": (6, 6),
        "Erdafitinib": (6, -12),
        "Panobinostat": (6, -12),
        "Binimetinib": (6, 5),
    }
    for r in rows:
        if r["drug"] in annotate_drugs:
            dx, dy = offsets[r["drug"]]
            ax.annotate(
                r["drug"], (r["gt_B2M"], r["pred_B2M"]), xytext=(dx, dy),
                textcoords="offset points", fontsize=8, color="#1E293B",
            )
    r_stat = cal["across_perturbation_ranking"]["A549_pooled_PB20"]["b2m_pearson"]
    rho_stat = cal["across_perturbation_ranking"]["A549_pooled_PB20"]["b2m_spearman"]
    ax.set_title(
        f"A. A549 PB20 Across-Drug Ranking (n=16)\nr = {r_stat['r']:+.3f} (p = {r_stat['p']:.2f}), rho = {rho_stat['rho']:+.3f}",
        fontsize=10.5, fontweight="bold",
    )
    ax.set_xlabel("Tahoe-100M Measured B2M (log2FC)", fontsize=9.5)
    ax.set_ylabel("CellGemma Predicted B2M (log1p delta)", fontsize=9.5)
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: Mean-delta-global mode collapse across tracked genes (n=5,430 runs)
    ax = axes[1]
    _style_ax(ax)
    fb = cal["mean_delta_global_fallback"]
    genes_sorted = sorted(fb.keys(), key=lambda g: fb[g]["mode_pct"], reverse=True)
    pcts = [fb[g]["mode_pct"] for g in genes_sorted]
    bar_colors = [C_RED if g == "CD274" else (C_AMBER if g == "B2M" else C_BLUE) for g in genes_sorted]
    y_pos = np.arange(len(genes_sorted))
    ax.barh(y_pos, pcts, color=bar_colors, alpha=0.88, edgecolor="white")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(genes_sorted, fontsize=9)
    ax.invert_yaxis()
    for i, (g, pct) in enumerate(zip(genes_sorted, pcts)):
        val_txt = f"{pct:.1f}% ({fb[g]['mode_value']:+.4f})"
        ax.text(pct + 1.5, i, val_txt, va="center", fontsize=7.8, color="#0F172A")
    ax.set_xlim(0, 145)
    ax.set_xlabel("Exact Mode-Value Collapse (% of 5,430 tahoe runs)", fontsize=9.5)
    ax.set_title("B. Exact mean_delta_global Fallback\n(CD274 = 94.7% mode + 1.7% zero)", fontsize=10.5, fontweight="bold")

    # Panel C: Hard Sign Inversions on TRUE unscaled twin y-axes (aligned zero line)
    ax = axes[2]
    ax.spines["top"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color=C_GRAY)
    ax.set_axisbelow(True)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)

    invs = cal["hard_sign_inversions"][:5]
    labels = [f"{r['drug']}\n({r['context'].split(' (')[0]})" for r in invs]
    gt_vals = [r["gt_MHC3"] for r in invs]
    pr_vals = [r["pred_MHC3"] for r in invs]
    x_pos = np.arange(len(invs))
    w = 0.36

    b1 = ax.bar(x_pos - w / 2, gt_vals, w, color=C_SLATE, label="Tahoe-100M Measured MHC3 (left, log2FC)")
    b2 = ax2.bar(x_pos + w / 2, pr_vals, w, color=C_RED, label="CellGemma Predicted MHC3 (right, log1p)")
    ax.axhline(0.0, color="#0F172A", linewidth=1.0)

    # Align zero identically on both y-axes (12:1 ratio; left: [-5.4, +4.32], right: [-0.45, +0.36])
    ax.set_ylim(-5.4, 4.32)
    ax2.set_ylim(-0.45, 0.36)
    ax.set_yticks([-5, -4, -3, -2, -1, 0, 1, 2, 3])
    ax2.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
    ax.tick_params(axis="y", colors=C_SLATE)
    ax2.tick_params(axis="y", colors=C_RED)

    for i, r in enumerate(invs):
        ax.text(i - w / 2, gt_vals[i] - 0.15, f"{r['gt_MHC3']:.2f}", ha="center", va="top", fontsize=7.8, color=C_SLATE)
        ax2.text(i + w / 2, pr_vals[i] + 0.010, f"+{r['pred_MHC3']:.2f}", ha="center", va="bottom", fontsize=7.8, color=C_RED, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=7.8, rotation=15, ha="right")
    ax.set_ylabel("Tahoe-100M Measured MHC3 (log2FC)", fontsize=9.2, color=C_SLATE)
    ax2.set_ylabel("CellGemma Predicted MHC3 (log1p delta)", fontsize=9.2, color=C_RED)
    ax.set_title("C. Hard Sign Inversions (Twin Axes)\n(Negative Measured -> Positive Predicted)", fontsize=10.5, fontweight="bold")
    handles = [b1, b2]
    ax.legend(handles, [h.get_label() for h in handles], loc="upper left", fontsize=7.4, frameon=True)

    fig.suptitle(
        "CellGemma tahoe Decoder: Calibration, Fallback Collapse & Ranking Failure (Potentially In-Corpus)",
        fontsize=12.5, fontweight="bold", y=1.03,
    )
    _save_clean(fig, out_dir / "fig1_calibration_and_ranking_collapse.png")


def build_fig2(report: dict[str, Any], out_dir: Path) -> None:
    """Fig 2: Silent truncation logging bug (split R02 caps), R12 bimodal runaway, and df=9 cap drift."""
    dec = report["decoding"]
    r12_raw = json.loads((REPO_ROOT / "data" / "raw" / "runs" / "tahoe_r12_8192tok_audit.json").read_text(encoding="utf-8"))["records"]
    r12_toks = [r["gen_tokens"] for r in r12_raw]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.3))
    fig.subplots_adjust(wspace=0.33)

    # Panel A: Silent truncation bug across rounds with token & truncation logs (split R02_2048 vs R02_4096)
    ax = axes[0]
    _style_ax(ax)
    rounds = [r for r in dec["per_round_token_audit"] if r["ge_3000_tok_pct"] is not None and r["logged_truncated_pct"] is not None]
    r_names = [
        r["round"].replace("R02_2048", "R02\n(2048)").replace("R02_4096", "R02\n(4096)")
        for r in rounds
    ]
    ge3k = [r["ge_3000_tok_pct"] for r in rounds]
    logged = [r["logged_truncated_pct"] for r in rounds]
    x = np.arange(len(r_names))
    w = 0.38
    ax.bar(x - w / 2, ge3k, w, color=C_AMBER, label=">= 3,000 gen tokens (%)")
    ax.bar(x + w / 2, logged, w, color=C_BLUE, label="Logged truncated=True (%)")
    # Place callout cleanly in open whitespace at top left (ylim=124) pointing to R02(4096) & R03
    ax.annotate(
        "Silent 8192 bug:\nR02(4096) & R03 log 0.0%\ndespite 63-69% >=3k tok",
        xy=(2.0, 70.0),
        xytext=(0.15, 102.0),
        arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.3},
        fontsize=7.8,
        color=C_RED,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FEF2F2", "edgecolor": C_RED, "alpha": 0.92},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(r_names, fontsize=7.8, rotation=25, ha="right")
    ax.set_ylim(0, 126)
    ax.set_ylabel("Percentage of Runs (%)", fontsize=9.5)
    ax.set_title("A. Silent Truncation Bug Across Rounds\n(Split R02 Caps; Partial Undercount R04-R08)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel B: R12 Bimodal Token Distribution (n=240, max_new_tokens=8192)
    ax = axes[1]
    _style_ax(ax)
    bins = np.linspace(0, 8000, 33)
    clean_t = [t for t in r12_toks if t < 7000]
    ceil_t = [t for t in r12_toks if t >= 7000]
    ax.hist(clean_t, bins=bins, color=C_TEAL, alpha=0.85, edgecolor="white", label=f"Clean EOS (n={len(clean_t)}, 20.8%)")
    ax.hist(ceil_t, bins=bins, color=C_RED, alpha=0.88, edgecolor="white", label=f"Context ceiling (n={len(ceil_t)}, 79.2%)")
    ax.axvline(4096, color=C_SLATE, linestyle="--", linewidth=1.2, label="Prior 4,096 cap")
    ax.set_xlabel("Generated Tokens per Run", fontsize=9.5)
    ax.set_ylabel("Number of Runs (n = 240)", fontsize=9.5)
    ax.set_title("B. R12 Bimodal Runaway Distribution\n(max_new_tokens=8192, mlen=12288)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper center", fontsize=8)

    # Panel C: Paired Cap Drift R10 (4096) -> R12 (8192) on Profile-Level df=9
    ax = axes[2]
    _style_ax(ax)
    arms = dec["r12_8192tok_bimodal_audit"]["r10_vs_r12_paired_arms"]
    arm_labels = [f"{a['cell_line']}\n{a['label'].replace('Combo_', '').replace('_alone', '')}" for a in arms]
    v10 = [a["r10_probe_score_mean"] for a in arms]
    v12 = [a["r12_probe_score_mean"] for a in arms]
    y = np.arange(len(arms))
    h = 0.36
    ax.barh(y - h / 2, v10, h, color=C_BLUE, label="R10 (4,096 cap)")
    ax.barh(y + h / 2, v12, h, color=C_RED, label="R12 (8,192 cap)")
    for i, a in enumerate(arms):
        p = a["probe_score_p"]
        if p < 0.05:
            ptxt = "p<1e-6" if p < 1e-6 else f"p={p:.4f}"
            ax.text(max(v10[i], v12[i]) + 0.015, i, ptxt, va="center", fontsize=8, color=C_RED, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(arm_labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.74)
    ax.set_xlabel("Unweighted 4-Gene Probe Score (log1p)", fontsize=9.5)
    ax.set_title("C. Output Drift Under Cap Expansion\n(Profile-Level Paired t-Test, df = 9)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "Autoregressive Runaway Generation, Silent Context Truncation, and Cap-Dependent Drift",
        fontsize=12.5, fontweight="bold", y=1.03,
    )
    _save_clean(fig, out_dir / "fig2_runaway_and_silent_truncation.png")


def build_fig3(report: dict[str, Any], out_dir: Path) -> None:
    """Fig 3: Round 13 sampling/repetition-penalty trap & scoped (1 drug x 1 line x 11 genes) dedup ablation."""
    r13 = report["decoding"]["r13_decoding_and_dedup_ablation"]
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2))
    fig.subplots_adjust(wspace=0.33)

    # Panel A: Regime-level truncation & exact 1024/1024 non-terminating rate (3-line clean x-labels)
    ax = axes[0]
    _style_ax(ax)
    regs = r13["regime_summary"]
    names = [f"{r['regime'].split('_')[0]}\nT={r['temperature']:.1f}\nrp={r['repetition_penalty']:.2f}" for r in regs]
    trunc = [r["truncation_pct"] for r in regs]
    nonterm_pct = [100.0 * r["exact_1024_1024_non_terminating_count"] / r["n_obs"] for r in regs]
    x = np.arange(len(regs))
    w = 0.36
    ax.bar(x - w / 2, trunc, w, color=C_RED, label="Truncated at 4096 (%)")
    ax.bar(x + w / 2, nonterm_pct, w, color=C_PURPLE, label="Exact 1024/1024 non-terminating (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.2)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage of Part 1 Runs (%)", fontsize=9.5)
    ax.set_title("A. rp > 1.0 Aggravates EOS Suppression\n(79.3% at rp>1.0 vs 62.5% at rp=1.0)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel B: Scoped dedup accuracy (1 drug x 1 line x 11 genes: COLO205 + Afatinib 0.5 uM)
    ax = axes[1]
    _style_ax(ax)
    acc = r13["dedup_accuracy_colo205_afatinib"]
    r_labels = [a["regime"].split("_")[0] + "\n" + a["regime"].split("_")[2] for a in acc]
    raw_r = [a["raw_pearson_r"] for a in acc]
    ded_r = [a["dedup_pearson_r"] for a in acc]
    x = np.arange(len(acc))
    w = 0.36
    ax.bar(x - w / 2, raw_r, w, color=C_SLATE, label="Raw gene list (last-occurrence)")
    ax.bar(x + w / 2, ded_r, w, color=C_TEAL, label="First-occurrence dedup")
    for i, a in enumerate(acc):
        tag = f"{a['delta_pearson_r']:+.3f}"
        col = C_TEAL if a["improved"] else C_RED
        ax.text(i, max(raw_r[i], ded_r[i]) + 0.015, tag, ha="center", va="bottom", fontsize=8, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels, fontsize=8.5)
    ax.set_ylim(0.50, 0.96)
    ax.set_ylabel("11-Gene Pearson r vs Tahoe-100M", fontsize=9.5)
    ax.set_title("B. Dedup Sensitivity (Scoped: 1 Drug x 1 Line\nx 11 Genes — COLO 205 + Afatinib)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8)

    # Panel C: PPP1R15A amplitude shift under dedup across all 3 R0 combo arms
    ax = axes[2]
    _style_ax(ax)
    shifts = r13["r0_combo_ppp1r15a_dedup_shift"]
    lines = [s["cell_line"] for s in shifts]
    raw_p = [s["raw_PPP1R15A"] for s in shifts]
    ded_p = [s["dedup_PPP1R15A"] for s in shifts]
    x = np.arange(len(lines))
    w = 0.34
    ax.bar(x - w / 2, raw_p, w, color=C_SLATE, label="Raw PPP1R15A (log1p)")
    ax.bar(x + w / 2, ded_p, w, color=C_AMBER, label="Dedup PPP1R15A (log1p)")
    for i, s in enumerate(shifts):
        ax.text(i + w / 2, ded_p[i] + 0.006, f"+{s['pct_change']:.1f}%", ha="center", va="bottom", fontsize=8.5, color=C_AMBER, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(lines, fontsize=9)
    ax.set_ylim(0, 0.28)
    ax.set_ylabel("Predicted PPP1R15A Delta (log1p)", fontsize=9.5)
    ax.set_title("C. Dedup Unintended Shift on R0 Combos\n(PPP1R15A Rises +41%-44% Across Lines)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Round 13 Decoding & Deduplication Ablation (n = 360 tahoe Runs)", fontsize=12.5, fontweight="bold", y=1.03)
    _save_clean(fig, out_dir / "fig3_r13_sampling_and_dedup_ablation.png")


def build_fig4(report: dict[str, Any], out_dir: Path) -> None:
    """Fig 4: Input-representation OOD inflation (SC vs PB20) and control pseudoreplication."""
    io = report["input_ood"]
    dh = report["design_hygiene"]["control_pseudoreplication"]

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.5))
    fig.subplots_adjust(wspace=0.48)

    # Panel A: SC vs PB20 inflation ratio across all 14 matched arms
    ax = axes[0]
    _style_ax(ax)
    arms = sorted(io["matched_arms"], key=lambda a: a["sc_to_pb20_ratio"], reverse=True)
    labels = [f"{a['cell_line']} | {a['label'].replace('Combo_', '').replace('_0.5uM', '')}" for a in arms]
    ratios = [a["sc_to_pb20_ratio"] for a in arms]
    cols = [C_RED if a["label"] == "IFNG_alone" else (C_AMBER if a["sc_to_pb20_ratio"] > 1.5 else C_BLUE) for a in arms]
    y = np.arange(len(arms))
    ax.barh(y, ratios, color=cols, alpha=0.88, edgecolor="white")
    ax.axvline(1.0, color="#0F172A", linestyle="--", linewidth=1.2, label="1.0x (no input shift)")
    for i, r in enumerate(ratios):
        ax.text(r + 0.12, i, f"{r:.2f}x", va="center", fontsize=8.2, color="#0F172A")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 9.6)
    ax.set_xlabel("Sparse Single-Cell / Matched PB20 Score Ratio", fontsize=9.5)
    ax.set_title("A. Input-Representation OOD Shift (n = 14 Matched Arms)\nRed = IFNG_alone (2.11x-8.38x Inflation)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: Control Pseudoreplication Pairwise Pearson r across all 10 cohorts
    ax = axes[1]
    _style_ax(ax)
    cohorts = sorted(dh["cohorts"], key=lambda c: c["pairwise_r_mean"], reverse=True)
    c_labels = [f"{c['cell_line']} ({c['decoder']}, n={c['n_profiles']})" for c in cohorts]
    means = [c["pairwise_r_mean"] for c in cohorts]
    mins = [c["pairwise_r_min"] for c in cohorts]
    maxs = [c["pairwise_r_max"] for c in cohorts]
    y = np.arange(len(cohorts))
    cols = [C_PURPLE if c["decoder"] == "dong" else C_TEAL for c in cohorts]
    ax.hlines(y, mins, maxs, color=cols, linewidth=3.0, alpha=0.65)
    ax.scatter(means, y, color=cols, s=70, zorder=4)
    ax.scatter(mins, y, color=cols, s=28, marker="|", zorder=4)
    ax.scatter(maxs, y, color=cols, s=28, marker="|", zorder=4)
    for i, c in enumerate(cohorts):
        ax.text(maxs[i] + 0.006, i, f"{c['pairwise_r_min']:.3f}-{c['pairwise_r_max']:.3f}", va="center", fontsize=8, color="#0F172A")
    ax.set_yticks(y)
    ax.set_yticklabels(c_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.72, 1.02)
    ax.set_xlabel("Pairwise Pearson r Across Control Pseudobulk Profiles", fontsize=9.5)
    ax.set_title("B. Control Pseudoreplication Across All 10 Cohorts\n(Resampled From 2-3 DMSO Wells or 1 PBMC3k Donor)", fontsize=10.5, fontweight="bold")

    fig.suptitle("Input-Distribution Sensitivity (SC vs PB20) and Control Pseudoreplication Audit", fontsize=12.5, fontweight="bold", y=1.02)
    _save_clean(fig, out_dir / "fig4_input_ood_and_pseudoreplication.png")


def build_fig5(report: dict[str, Any], out_dir: Path) -> None:
    """Fig 5: K562 decoder length-feature confound (df=4), constant collapse, and clean R7 top_up frequencies."""
    dp = report["decoder_priors"]
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2))
    fig.subplots_adjust(wspace=0.44)

    # Panel A: 512 -> 1536 token cap shift on WARS1 (deduplicated canonical pairs, cell-level df=4)
    ax = axes[0]
    _style_ax(ax)
    pairs = dp["length_feature_confound_512_vs_1536"]
    labels = [p["label"].replace("_DKD", "\nDKD") for p in pairs]
    v512 = [p["WARS1_512_mean"] for p in pairs]
    v1536 = [p["WARS1_1536_mean"] for p in pairs]
    x = np.arange(len(pairs))
    w = 0.36
    ax.bar(x - w / 2, v512, w, color=C_BLUE, label="512-tok cap (99.6% trunc)")
    ax.bar(x + w / 2, v1536, w, color=C_RED, label="1,536-tok cap (82.5% trunc)")
    for i, p in enumerate(pairs):
        sig = f"\np={p['WARS1_paired_p']:.4f}" if p["WARS1_paired_p"] < 0.05 else "\n(NS, df=4)"
        if p["WARS1_fold_change"] == 1.0:
            sig = ""
        ax.text(i + w / 2, v1536[i] + 0.010, f"{p['WARS1_fold_change']:.2f}x{sig}", ha="center", va="bottom", fontsize=7.6, color=C_RED, fontweight="bold")
    ax.axhline(0.0408, color=C_SLATE, linestyle=":", linewidth=1.2, label="WARS1 fallback (+0.0408)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 0.50)
    ax.set_ylabel("Predicted WARS1 Delta (log1p)", fontsize=9.5)
    ax.set_title("A. Length-Feature Confound (512 vs 1536 tok)\n& EGFR-Null Peak (+0.399, df = 4)", fontsize=10.2, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6)

    # Panel B: Zero-variance constant collapse vs active arms across K562 R1-R6
    ax = axes[1]
    _style_ax(ax)
    zv_seen = {}
    for a in dp["zero_variance_constant_fallback_arms"]:
        zv_seen.setdefault(a["label"], a)
    active_512 = sorted(
        [a for a in dp["all_28_arms"] if a["max_new_tokens"] == 512 and a["WARS1_sd"] > 0],
        key=lambda a: a["WARS1_mean"],
        reverse=True,
    )
    act_seen = {}
    for a in active_512:
        act_seen.setdefault(a["label"], a)
    show = list(act_seen.values())[:5] + list(zv_seen.values())
    s_labs = [a["label"] for a in show]
    s_means = [a["WARS1_mean"] for a in show]
    s_sds = [a["WARS1_sd"] for a in show]
    cols = [C_TEAL if a["WARS1_sd"] > 0 else C_AMBER for a in show]
    y = np.arange(len(show))
    ax.barh(y, s_means, xerr=s_sds, color=cols, alpha=0.88, capsize=3, edgecolor="white")
    for i, a in enumerate(show):
        if a["WARS1_sd"] == 0.0:
            ax.text(a["WARS1_mean"] + 0.008, i, "sd = 0.0000 (exact fallback)", va="center", fontsize=7.8, color="#92400E", fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(s_labs, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.34)
    ax.set_xlabel("WARS1 Mean +/- SD (log1p, 512-tok cap)", fontsize=9.5)
    ax.set_title("B. Zero-Variance Constant Collapse\n(5 Arms Identical at +0.0408)", fontsize=10.2, fontweight="bold")

    # Panel C: Clean Top-12 Empirical Raw K562 R7 top_up Frequencies (n=40 runs)
    ax = axes[2]
    _style_ax(ax)
    top12 = dp["r7_exact_top_up_frequencies"][:12]
    g_names = [r["gene"] for r in top12]
    cnts = [r["count"] for r in top12]
    y = np.arange(len(top12))
    ax.barh(y, cnts, color=C_BLUE, alpha=0.88, edgecolor="white")
    for i, c in enumerate(cnts):
        ax.text(c + 0.5, i, f"{c}/40", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(g_names, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 32)
    ax.set_xlabel("Appearances in Top-5 Upregulated Genes (n = 40)", fontsize=9.5)
    ax.set_title("C. Empirical K562 R7 top_up Frequencies\n(1,536-Token Cap, Top 12 Genes)", fontsize=10.2, fontweight="bold")

    fig.suptitle("K562 ExpressionDecoder Diagnostics: Length Confound, Constant Collapse & Prior Hallucination", fontsize=12.5, fontweight="bold", y=1.03)
    _save_clean(fig, out_dir / "fig5_k562_decoder_length_and_priors.png")


def build_fig6(report: dict[str, Any], out_dir: Path) -> None:
    """Fig 6: OOD composition — tahoe 9-line PB20 additivity, dong dual p vs BH-FDR q, and rollout audit."""
    oc = report["ood_composition"]
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5))
    fig.subplots_adjust(wspace=0.40, bottom=0.18)

    # Panel A: 9-Line PB20 MEK+IFNG Additivity Residuals & Truncation
    ax = axes[0]
    _style_ax(ax)
    mek9 = [a for a in oc["tahoe_pb20_double_ood_factorials"]["arms"] if a["is_primary_9line_mek"]]
    mek9 = sorted(mek9, key=lambda a: a["additivity_residual"], reverse=True)
    labs = [
        f"{a['cell_line']} ({a['round']})\n[{a['combo_trunc_pct']:.0f}% log*]"
        if a["round"] == "R03"
        else f"{a['cell_line']} ({a['round']})\n[{a['combo_trunc_pct']:.0f}% trunc]"
        for a in mek9
    ]
    resids = [a["additivity_residual"] for a in mek9]
    cols = [C_RED if r < 0 else C_BLUE for r in resids]
    y = np.arange(len(mek9))
    ax.barh(y, resids, color=cols, alpha=0.85, edgecolor="white")
    ax.axvline(0.0, color="#0F172A", linewidth=1.0)
    for i, a in enumerate(mek9):
        off = 0.01 if a["additivity_residual"] >= 0 else -0.01
        ha = "left" if a["additivity_residual"] >= 0 else "right"
        ax.text(a["additivity_residual"] + off, i, f"q={a['mek_9line_additivity_bh_q']:.2f}", va="center", ha=ha, fontsize=7.8, color="#1E293B")
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(-0.30, 0.36)
    ax.set_xlabel("Additivity Residual: Combo - Drug - IFNG", fontsize=9.5)
    ax.set_title("A. Double-OOD Prompt Additivity (9 PB20 Lines)\n0/9 Survive BH-FDR q<0.05 (77-100% R10-11 Trunc)", fontsize=9.8, fontweight="bold")
    fig.text(
        0.12, 0.02,
        "*R03 logged 0% truncation due to the max_model_len=8192 silent context-ceiling bug (68.7% of R03 runs >= 3,000 tokens).",
        fontsize=8.2, color=C_SLATE, style="italic",
    )

    # Panel B: dong Cross-Decoder OOD Screen — Dual Raw p vs BH-FDR q on dEff
    ax = axes[1]
    _style_ax(ax)
    dong_arms = sorted(oc["dong_cross_decoder_ood_screen"]["stimulated_arms"], key=lambda a: a["dEff_p_raw"])
    d_labs = [
        a["condition"].replace("+Stim", "").replace("_0.25uM", "").replace("_0.5uM", "") + f"\n({a['truncation_pct']:.0f}% trunc)"
        for a in dong_arms
    ]
    raw_p = [a["dEff_p_raw"] for a in dong_arms]
    bh_q = [a["dEff_q_bh"] for a in dong_arms]
    y = np.arange(len(dong_arms))
    h = 0.36
    ax.barh(y - h / 2, raw_p, h, color=C_AMBER, label="Exact raw p (df=9)")
    ax.barh(y + h / 2, bh_q, h, color=C_PURPLE, label="BH-FDR q (9 arms)")
    ax.axvline(0.05, color=C_RED, linestyle="--", linewidth=1.3, label="alpha = 0.05")
    ax.set_yticks(y)
    ax.set_yticklabels(d_labs, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.68)
    ax.set_xlabel("Two-Sided p / BH-FDR q Value on dEff", fontsize=9.5)
    ax.set_title("B. dong Direct OOD Screen (df=9, 70-93% Trunc)\n4/9 Nominal p<0.05 vs 0/9 BH-FDR q<0.05", fontsize=9.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel C: Multi-turn Rollout v1-v4 Executed-Denominator Truncation & Degenerate CD274 Gate
    ax = axes[2]
    _style_ax(ax)
    vers = oc["rollout_structural_audit"]["by_version"]
    v_labs = [v["version"] for v in vers]
    tu_tr = [v["tumor_trunc_pct_of_executed"] for v in vers]
    tc_tr = [v["tcell_trunc_pct_of_executed"] for v in vers]
    gate = [v["cd274_gate_ge_0p05_pct_of_executed"] for v in vers]
    x = np.arange(len(vers))
    w = 0.27
    ax.bar(x - w, tu_tr, w, color=C_BLUE, label="Tumor trunc (% executed)")
    ax.bar(x, tc_tr, w, color=C_RED, label="T-cell trunc (% executed)")
    ax.bar(x + w, gate, w, color=C_TEAL, label="CD274 >= 0.05 gate (% executed)")
    ax.annotate(
        "v3 silent\n8192 bug",
        xy=(2, 2.5),
        xytext=(1.7, 36),
        arrowprops={"arrowstyle": "->", "color": C_SLATE, "lw": 1.2},
        fontsize=8,
        color=C_SLATE,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(v_labs, fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percentage of Executed Turns (%)", fontsize=9.5)
    ax.set_title("C. Multi-Turn Rollouts (v1-v4, 671 Exec Tumor Turns)\nCD274 Gate Fires 1.9%; v4 0/4 Sig (df=4)", fontsize=9.6, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4)

    fig.suptitle(
        "Double-OOD Composition, Cross-Decoder Instability (dong), and Autoregressive Rollout Flaws",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    _save_clean(fig, out_dir / "fig6_ood_composition_and_rollouts.png")


def main() -> None:
    report_path = REPO_ROOT / "results" / "diagnostics_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / "figures"

    build_fig1(report, out_dir)
    build_fig2(report, out_dir)
    build_fig3(report, out_dir)
    build_fig4(report, out_dir)
    build_fig5(report, out_dir)
    build_fig6(report, out_dir)
    print(f"Generated 6 metadata-stripped diagnostic figures in {out_dir}")


if __name__ == "__main__":
    main()
