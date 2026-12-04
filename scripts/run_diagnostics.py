"""Deterministic entry point: recompute all diagnostics directly from data/raw/."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from cellgemma_diagnostics.audit_calibration import run_calibration_audit
from cellgemma_diagnostics.audit_decoder_priors import run_decoder_priors_audit
from cellgemma_diagnostics.audit_decoding import run_decoding_audit
from cellgemma_diagnostics.audit_design_hygiene import run_design_hygiene_audit
from cellgemma_diagnostics.audit_input_ood import run_input_ood_audit
from cellgemma_diagnostics.audit_inventory import run_inventory_audit
from cellgemma_diagnostics.audit_ood_composition import run_ood_composition_audit


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_report(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run all 7 diagnostic auditors in memory and return the canonical dict."""
    return {
        "schema_version": "1.0",
        "model_id": "google/cellgemma-e4b",
        "inventory": run_inventory_audit(repo_root),
        "calibration": run_calibration_audit(repo_root),
        "decoding": run_decoding_audit(repo_root),
        "input_ood": run_input_ood_audit(repo_root),
        "decoder_priors": run_decoder_priors_audit(repo_root),
        "ood_composition": run_ood_composition_audit(repo_root),
        "design_hygiene": run_design_hygiene_audit(repo_root),
    }


def export_tables(report: dict[str, Any], tables_dir: Path) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Corpus inventory
    _write_csv(tables_dir / "corpus_inventory.csv", report["inventory"]["by_file"])

    # 2. Mean-delta-global fallback rates across 11 tracked genes
    fb_rows = [
        {"gene": g, **stats}
        for g, stats in report["calibration"]["mean_delta_global_fallback"].items()
    ]
    _write_csv(tables_dir / "tahoe_fallback_rates.csv", fb_rows)

    # 3. Across-perturbation ranking summary
    across_rows = []
    for cohort, obj in report["calibration"]["across_perturbation_ranking"].items():
        across_rows.append({
            "cohort": cohort,
            "n_drugs": obj["n_drugs"],
            "b2m_pearson_r": round(obj["b2m_pearson"]["r"], 4) if obj["b2m_pearson"]["r"] is not None else None,
            "b2m_pearson_p": round(obj["b2m_pearson"]["p"], 5) if obj["b2m_pearson"]["p"] is not None else None,
            "b2m_spearman_rho": round(obj["b2m_spearman"]["rho"], 4) if obj["b2m_spearman"]["rho"] is not None else None,
            "b2m_sign_agree_pct": obj["b2m_sign_agree_pct"],
            "mhc3_pearson_r": round(obj["mhc3_pearson"]["r"], 4) if obj["mhc3_pearson"]["r"] is not None else None,
            "mhc3_pearson_p": round(obj["mhc3_pearson"]["p"], 5) if obj["mhc3_pearson"]["p"] is not None else None,
            "mhc3_spearman_rho": round(obj["mhc3_spearman"]["rho"], 4) if obj["mhc3_spearman"]["rho"] is not None else None,
            "mhc3_sign_agree_pct": obj["mhc3_sign_agree_pct"],
        })
    _write_csv(tables_dir / "tahoe_across_drug_ranking.csv", across_rows)

    # 4. Within-perturbation gene-panel concordance
    within_rows = []
    for cohort, lst in report["calibration"]["within_perturbation_concordance"].items():
        for row in lst:
            within_rows.append({"cohort": cohort, **row})
    _write_csv(tables_dir / "tahoe_within_drug_concordance.csv", within_rows)

    # 5. Per-round token distributions & truncation audit
    _write_csv(tables_dir / "tahoe_per_round_tokens.csv", report["decoding"]["per_round_token_audit"])

    # 6. R10 vs R12 paired cap drift
    _write_csv(
        tables_dir / "r10_vs_r12_cap_drift.csv",
        report["decoding"]["r12_8192tok_bimodal_audit"]["r10_vs_r12_paired_arms"],
    )

    # 7. R13 decoding regime & dedup ablation
    _write_csv(
        tables_dir / "r13_decoding_arms.csv",
        report["decoding"]["r13_decoding_and_dedup_ablation"]["per_arm_metrics"],
    )
    _write_csv(
        tables_dir / "r13_dedup_accuracy_1drug_1line_11genes.csv",
        report["decoding"]["r13_decoding_and_dedup_ablation"]["dedup_accuracy_colo205_afatinib"],
    )

    # 8. Input-representation OOD shift (SC vs PB20)
    _write_csv(tables_dir / "input_ood_sc_vs_pb20.csv", report["input_ood"]["matched_arms"])

    # 9. K562 length-feature confound & R7 top_up
    _write_csv(
        tables_dir / "k562_length_confound_512_vs_1536.csv",
        report["decoder_priors"]["length_feature_confound_512_vs_1536"],
    )
    _write_csv(
        tables_dir / "k562_r7_exact_top_up.csv",
        report["decoder_priors"]["r7_exact_top_up_frequencies"],
    )

    # 10. OOD composition: tahoe PB20 factorials, dong dual p/q, R13 dong, rollouts
    _write_csv(
        tables_dir / "tahoe_pb20_ood_factorials.csv",
        report["ood_composition"]["tahoe_pb20_double_ood_factorials"]["arms"],
    )
    _write_csv(
        tables_dir / "dong_ood_dual_p_and_bh_q.csv",
        report["ood_composition"]["dong_cross_decoder_ood_screen"]["stimulated_arms"],
    )
    _write_csv(
        tables_dir / "dong_r13_regime_instability.csv",
        report["ood_composition"]["dong_cross_decoder_ood_screen"]["r13_part2_regime_instability"],
    )
    _write_csv(
        tables_dir / "rollout_v1_to_v4_audit.csv",
        report["ood_composition"]["rollout_structural_audit"]["by_version"],
    )

    # 11. Control pseudoreplication & legacy composite-metric leakage
    _write_csv(
        tables_dir / "control_pseudoreplication.csv",
        report["design_hygiene"]["control_pseudoreplication"]["cohorts"],
    )
    _write_csv(
        tables_dir / "legacy_composite_metric_drift.csv",
        report["design_hygiene"]["legacy_composite_metric_leakage"]["by_round"],
    )


def main() -> None:
    report = build_report(REPO_ROOT)
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "diagnostics_report.json"
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    export_tables(report, results_dir / "tables")
    print(f"Wrote {out_json} and CSV tables in {results_dir / 'tables'}")
    print(
        f"Inventory: {report['inventory']['executed_generations']} executed / "
        f"{report['inventory']['skipped_zero_token_turns']} skipped / "
        f"{report['inventory']['scheduled_slots']} slots | "
        f"checksum mismatches: {len(report['inventory']['checksum_mismatches'])}"
    )


if __name__ == "__main__":
    main()
