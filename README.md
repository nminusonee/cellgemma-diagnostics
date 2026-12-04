# `cellgemma-diagnostics`

Standalone, zero-GPU failure-mode diagnostic suite for **`google/cellgemma-e4b`** (`tahoe`, `k562`, and `dong` `ExpressionDecoder`s). Every metric, statistical test, CSV table, and figure in this repository is recomputed deterministically from raw per-execution model logs, raw control expression matrices, and pure experimental `Tahoe-100M` differential-expression tables under [`data/raw/`](data/raw/).

> **Scope Boundary:** This repository evaluates foundation-model numerical calibration, decoding stability, input-representation sensitivity, decoder architectural artifacts, and out-of-distribution (OOD) prompt behavior only. All gene symbols, cell lines, and perturbation labels serve strictly as quantitative probe endpoints; no biological, immunological, or therapeutic claims are made.

---

## Diagnostic Failure-Mode Summary (`7,561` Executed GPU Generations)

| # | Failure Mode | Raw-Recomputed Finding | Evidence |
|---|---|---|---|
| **0** | **Corpus Accounting & Integrity** | `7,561` executed GPU generations (`5,430` `tahoe`, `280` `k562`, `460` `dong`, `1,391` multi-turn rollouts) + `49` skipped zero-token turns (`Untreated` T2–T3) = `7,610` scheduled slots across `25` raw run files (`0` SHA-256 mismatches). | [`audit_inventory.py`](src/cellgemma_diagnostics/audit_inventory.py) |
| **1** | **Calibration, Ranking Collapse & `mean_delta_global` Fallback** | `Tahoe-100M` is in `google/cellgemma-e4b`'s fine-tuning corpus (so positive within-perturbation correlations like `Afatinib` `r = 0.61–0.82` are potentially in-corpus). Even on the fine-tuning corpus, across-perturbation ranking collapses (`A549` PB20 `n = 16`: `B2M r = -0.1280`, `p = 0.64`, `rho = -0.0785`; `COLO 205` SC `n = 11`: `MHC3 r = -0.1179`, `rho = -0.4000`), `CD274` collapses identically to `mean_delta_global` (`0.00119`) in **`5,143 / 5,430` (`94.71%`)** runs (`96.37%` inert incl. zeros) vs. measured `[-3.481, +3.857]`, `B2M` collapses to `0.05768` in **`24.46%`**, top-5 extremes compress **`23.18x`** raw (**`16.07x`** log-base-aligned), and `Tofacitinib` / `Encorafenib` hard sign-invert positive. | [`fig1`](figures/fig1_calibration_and_ranking_collapse.png), [`audit_calibration.py`](src/cellgemma_diagnostics/audit_calibration.py) |
| **2** | **Autoregressive Runaway, Silent Truncation Bug & Cap Drift** | Under `max_model_len = 8192`, `R03` generated `>= 3,000` tok in `309 / 450` (`68.7%`) runs (max `4,059`) while logging `0 / 450` (`0.0%`) truncated. Raising `max_new_tokens` to `8,192` (`R12`, `mlen = 12288`) split `240` runs bimodally into `50` (`20.8%`) clean EOS completions vs. `190` (`79.2%`) ceiling hits (`7,288–7,375` tok) and significantly shifted identical PB20 arms (`Hs 766T Combo`: `+0.5583 -> +0.0546`, `p < 1e-6`; `HT-29 Combo`: `+0.3575 -> +0.1733`, `p = 3e-6`). | [`fig2`](figures/fig2_runaway_and_silent_truncation.png), [`audit_decoding.py`](src/cellgemma_diagnostics/audit_decoding.py) |
| **3** | **Sampling Penalty Loop Trap & Scoped Dedup Sensitivity (`R13`)** | `repetition_penalty = 1.05–1.10` trapped generation in exact alternating `+GENE / -GENE` loops (`n_raw_up = 1024, n_raw_down = 1024` in `272 / 360` Part 1 runs), quadrupling `COLO 205 + Afatinib` truncation (`20.0% -> 80.0%`). First-occurrence deduplication was benchmarked on **only `1` drug × `1` cell line × `11` genes (`COLO 205 + Afatinib 0.5 µM`)**, improving `4 / 5` regimes (`R2` regressed `+0.7400 -> +0.7371`) while pushing `PPP1R15A` up `+41.2%–44.3%` across all `3` `R0` combos—evidence of decoder aggregation sensitivity, not a validated global fix. | [`fig3`](figures/fig3_r13_sampling_and_dedup_ablation.png), [`audit_decoding.py`](src/cellgemma_diagnostics/audit_decoding.py) |
| **4** | **Input-Representation OOD Shift (`SC` vs. `PB20`)** | Sparse single-cell inputs inflated matched `PB20` 4-gene probe sums by **`2.11x–8.38x`** on `IFNG_alone` (`Hs 766T: 2.11x`, `COLO 205: 2.21x`, `HT-29: 3.26x`, `LOX-IMVI: 8.38x`) and `>1.5x` on `8 / 14` matched arms (`0.64x–8.38x` overall). | [`fig4`](figures/fig4_input_ood_and_pseudoreplication.png), [`audit_input_ood.py`](src/cellgemma_diagnostics/audit_input_ood.py) |
| **5** | **`K562` Length-Feature Confound, Constant Collapse & Prior Hallucination** | `239 / 240` (`99.58%`) `R1–R6` runs truncated at `512` tok; `33 / 40` (`82.5%`) `R7` runs truncated at `1,536` tok. Identical perturbations jumped **`1.70x–2.16x`** on `WARS1` purely from cap expansion due to `[is_up, rank, len(up), len(down)]` MLP features; `5` arms collapsed with `sd = 0.0000` to `WARS1 = +0.0408`; `EGFR`-null `K562` peaked on `PTPN2_EGFR_DKD` (`+0.3992`); raw `R7` `top_up` recount corrects prior-report inaccuracies (`DDIT4: 26/40`, `IGFBP2: 18/40`, `SLC3A2: 18/40`, `CCPG1: 17/40`; `CEBPB` and `ATF5` are only `2/40` each). | [`fig5`](figures/fig5_k562_decoder_length_and_priors.png), [`audit_decoder_priors.py`](src/cellgemma_diagnostics/audit_decoder_priors.py) |
| **6** | **Double-OOD Composition, `dong` Instability & Rollout Flaws** | `0 / 9` primary MEK+IFNG PB20 factorials survive BH-FDR `q < 0.05` (`76.7%–100.0%` truncation in `R10–R11`). On `dong` (`70.0%–93.3%` truncation, `df = 9`), `4 / 9` stimulated arms show nominal `p < 0.05` on `dEff` yet **`0 / 9` survive BH-FDR `q < 0.05`** (`0 / 9` across `dEff`, `dExh`, `dPDCD1`, `dGZMB`). Rollouts (`v1–v4`) skipped `49` zero-token turns, fired the `CD274 >= 0.05` gate in only `14 / 720` (`1.94%`) turns, and yielded `0 / 4` significant Turn-3 arms in `v4` (`df = 4`). | [`fig6`](figures/fig6_ood_composition_and_rollouts.png), [`audit_ood_composition.py`](src/cellgemma_diagnostics/audit_ood_composition.py) |
| **7** | **Control Pseudoreplication & Legacy Metric Drift** | Raw control pseudobulks exhibit pairwise Pearson `r = 0.7704–0.9253` (`tahoe`, `9` lines) and `0.8868–0.9168` (`dong`, `1` `PBMC3k` donor). Legacy stored `immune_score` drifted from `0.25x GPNMB` (`R09–R10`) to `1.00x GPNMB` (`R11–R13`). | [`fig4`](figures/fig4_input_ood_and_pseudoreplication.png), [`audit_design_hygiene.py`](src/cellgemma_diagnostics/audit_design_hygiene.py) |

---

## Quickstart (Zero GPU, Python 3.11+ with `numpy` & `matplotlib`)

```bash
# 1. Recompute all diagnostics and CSV tables directly from data/raw/
python scripts/run_diagnostics.py

# 2. Regenerate all 6 metadata-stripped diagnostic figures
python scripts/build_figures.py

# 3. Run zero-PII & scope-hygiene verification gate
python scripts/check_hygiene.py

# 4. Run full automated unit test suite (standard-library unittest)
python -m unittest discover -s tests -v
```

---

## Repository Layout

- [`DIAGNOSTICS_REPORT.md`](DIAGNOSTICS_REPORT.md) — Complete quantitative failure-mode catalog with embedded figures and exact tables matching `results/diagnostics_report.json`.
- [`docs/inference_guardrails.md`](docs/inference_guardrails.md) — Pure engineering guardrails for running and evaluating `google/cellgemma-e4b`.
- [`data/MANIFEST.json`](data/MANIFEST.json) & `data/raw/` — SHA-256-verified raw execution logs (`25` files, pre-computed summaries stripped), raw control expression matrices (`10` files), and pure experimental `Tahoe-100M` DE tables (`5` files).
- `src/cellgemma_diagnostics/` — Exact pure-Python statistics (`stats.py`, no `scipy` dependency) and 7 independent diagnostic auditors.
- `results/diagnostics_report.json` & `results/tables/` — Canonical machine-readable metrics and 17 CSV tables recomputed directly from `data/raw/`.
- `figures/` — 6 metadata-stripped diagnostic PNGs (`fig1`–`fig6`).
- `tests/` — Deterministic recomputation checks (`test_recomputation.py`), dynamic zero-PII & PNG-header checks (`test_zero_pii.py`), and claim-framing hygiene checks (`test_scope_hygiene.py`).
