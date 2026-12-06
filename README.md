# `cellgemma-diagnostics`

Standalone, zero-GPU failure-mode diagnostic suite for **`google/cellgemma-e4b`** (`tahoe`, `k562`, and `dong` `ExpressionDecoder`s; HuggingFace commit [`6212145`](https://huggingface.co/google/cellgemma-e4b/commit/6212145e0131d3744171739ea5232afc6aaa7c76)). Every metric, statistical test, CSV table, and figure in this repository is recomputed deterministically from raw per-execution model logs, raw control expression matrices, and pure experimental `Tahoe-100M` differential-expression tables under [`data/raw/`](data/raw/).

> **Scope Boundary:** This repository evaluates foundation-model numerical calibration, decoding stability, input-representation sensitivity, decoder architectural artifacts, and out-of-distribution (OOD) prompt behavior only. All gene symbols, cell lines, and perturbation labels serve strictly as quantitative probe endpoints; no biological, immunological, or therapeutic claims are made.

---

## Diagnostic Failure-Mode Summary (`7,561` Executed GPU Generations)

| # | Failure Mode | Raw-Recomputed Finding | Evidence |
|---|---|---|---|
| **0** | **Corpus Accounting & Integrity** | `7,561` executed GPU generations (`5,430` `tahoe`, `280` `k562`, `460` `dong`, `1,391` multi-turn rollouts) + `49` skipped zero-token turns (`Untreated` T2–T3) = `7,610` scheduled slots across `25` raw run files (`0` SHA-256 mismatches). | [`audit_inventory.py`](src/cellgemma_diagnostics/audit_inventory.py) |
| **1** | **Calibration, Ranking Collapse & `mean_delta_global` Fallback** | `Tahoe-100M` is in `google/cellgemma-e4b`'s fine-tuning corpus (so positive within-perturbation correlations like `Afatinib` `r = 0.61–0.82` are potentially in-corpus). `CD274` collapses identically to `mean_delta_global` (`0.00119`) in **`5,143 / 5,430` (`94.71%`)** runs (`96.37%` inert incl. zeros) vs. measured `[-3.481, +3.857]`, `B2M` collapses to `0.05768` in **`24.46%`**, and across-perturbation ranking collapses (`A549` PB20 `n = 16`: `B2M r = -0.1280`, `p = 0.64`, `rho = -0.0785`; top-5 extremes compress **`23.18x`** raw / **`16.07x`** aligned; `Tofacitinib`/`Encorafenib` sign-invert positive). **Harness confound:** small-molecule runs passed PubChem uppercase Kekulé SMILES rather than RDKit aromatic SMILES (HF Discussions `#5`, `#9`), so ranking/sign-inversion metrics require re-validation under RDKit aromatic SMILES ([`inference_provenance.md`](docs/inference_provenance.md) §5). | [`fig1`](figures/fig1_calibration_and_ranking_collapse.png), [`audit_calibration.py`](src/cellgemma_diagnostics/audit_calibration.py) |
| **2** | **Autoregressive Runaway, Silent Truncation Bug & Cap Drift** | Under `max_model_len = 8192`, `R02_4096` (`41/150` runs `>= 3,900` tok) and `R03` (`309/450` runs `>= 3,000` tok, `129 >= 3,900` tok) logged `0.0%` truncated, and `R04`–`R08` each silently undercounted `33–91` ceiling runs. Raising `max_new_tokens` to `8,192` (`R12`, `100%` OOD `IFNG`/`Drug+IFNG` prompts, `mlen = 12288`) split `240` runs bimodally into `50` (`20.8%`) clean EOS completions vs. `190` (`79.2%`) ceiling hits (`7,288–7,375` tok) and significantly shifted identical PB20 arms at profile-level `df = 9` (`Hs 766T Combo`: `+0.5583 -> +0.0546`, `p < 1e-6`; `HT-29 Combo`: `+0.3575 -> +0.1733`, `p = 0.0015`). | [`fig2`](figures/fig2_runaway_and_silent_truncation.png), [`audit_decoding.py`](src/cellgemma_diagnostics/audit_decoding.py) |
| **3** | **EOS Suppression Under `rp > 1.0` & Scoped Dedup Sensitivity (`R13`)** | `repetition_penalty > 1.0` (`1.05–1.10`) aggravated EOS suppression / non-terminating alternating `+GENE / -GENE` generation to the `4,096`-token cap (`~80%–84%` unique genes): **`222 / 280` (`79.3%`)** under `rp > 1.0` vs. **`50 / 80` (`62.5%`)** under `rp = 1.00`, quadrupling `COLO 205 + Afatinib` truncation (`20.0% -> 80.0%`). First-occurrence deduplication was benchmarked on **only `1` drug × `1` cell line × `11` genes (`COLO 205 + Afatinib 0.5 µM`)**, improving `4 / 5` regimes (`R2` regressed `+0.7400 -> +0.7371`) while pushing `PPP1R15A` up `+41.2%–44.3%` across all `3` `R0` combos—evidence of decoder aggregation sensitivity, not a validated global fix. | [`fig3`](figures/fig3_r13_sampling_and_dedup_ablation.png), [`audit_decoding.py`](src/cellgemma_diagnostics/audit_decoding.py) |
| **4** | **Input-Representation OOD Shift (`SC` vs. `PB20`)** | Sparse single-cell inputs inflated matched `PB20` 4-gene probe sums by **`2.11x–8.38x`** on `IFNG_alone` (`Hs 766T: 2.11x`, `COLO 205: 2.21x`, `HT-29: 3.26x`, `LOX-IMVI: 8.38x`) and `>1.5x` on `8 / 14` matched arms (`0.64x–8.38x` overall). | [`fig4`](figures/fig4_input_ood_and_pseudoreplication.png), [`audit_input_ood.py`](src/cellgemma_diagnostics/audit_input_ood.py) |
| **5** | **`K562` Length-Feature Confound, Constant Collapse & Prior Hallucination** | `239 / 240` (`99.58%`) `R1–R6` runs truncated at `512` tok; `33 / 40` (`82.5%`) `R7` runs truncated at `1,536` tok. Identical perturbations shifted **`1.70x–2.16x`** on `WARS1` purely from cap expansion (`df = 4`: `PTPN2_EGFR_DKD` `2.16x`, `p = 0.0002`; `PTPN2_SOCS1_DKD` `1.82x`, `p = 0.121` NS; `PTPN2_ADAR_DKD` `1.70x`, `p = 0.254` NS); `5` arms collapsed with `sd = 0.0000` to `WARS1 = +0.0408`; `EGFR`-null `K562` peaked on `PTPN2_EGFR_DKD` (`+0.3992`); empirical `R7` `top_up` lists are dominated by `DDIT4` (`26/40`), `IGFBP2` (`18/40`), `SLC3A2` (`18/40`), and `CCPG1` (`17/40`). | [`fig5`](figures/fig5_k562_decoder_length_and_priors.png), [`audit_decoder_priors.py`](src/cellgemma_diagnostics/audit_decoder_priors.py) |
| **6** | **Double-OOD Composition, `dong` Instability & Rollout Flaws** | `0 / 9` primary MEK+IFNG PB20 factorials survive BH-FDR `q < 0.05` (`76.7%–100.0%` truncation in `R10–R11`). On `dong` (`70.0%–93.3%` truncation, `df = 9`), `4 / 9` stimulated arms show nominal `p < 0.05` on `dEff` yet **`0 / 9` survive BH-FDR `q < 0.05`** (`0 / 9` across `dEff`, `dExh`, `dPDCD1`, `dGZMB`). Rollouts (`v1–v4`) skipped `49` zero-token turns, fired the `CD274 >= 0.05` gate in only `14 / 720` (`1.94%`) tumor slots, truncated `68.26%` of executed tumor turns (`114/167`) and `87.78%` of T-cell turns (`158/180`) in `v4_pb20`, and yielded `0 / 4` significant Turn-3 arms in `v4` (`df = 4`). | [`fig6`](figures/fig6_ood_composition_and_rollouts.png), [`audit_ood_composition.py`](src/cellgemma_diagnostics/audit_ood_composition.py) |
| **7** | **Control Pseudoreplication & Legacy Metric Drift** | Raw control pseudobulks exhibit pairwise Pearson `r = 0.7704–0.9253` (`tahoe`, `9` lines) and `0.8868–0.9168` (`dong`, `1` `PBMC3k` donor). Legacy stored `immune_score` drifted from `0.25x GPNMB` (`R09–R10`) to `1.00x GPNMB` (`R11–R13`). | [`fig4`](figures/fig4_input_ood_and_pseudoreplication.png), [`audit_design_hygiene.py`](src/cellgemma_diagnostics/audit_design_hygiene.py) |

---

## Quickstart (Zero GPU, Python 3.11+ with `numpy` & `matplotlib`)

```bash
# 1. Recompute all diagnostics and CSV tables directly from data/raw/
python scripts/run_diagnostics.py

# 2. Regenerate all 6 metadata-stripped diagnostic figures
python scripts/build_figures.py

# 3. Run zero-PII & scope-hygiene verification gate (public mode + optional maintainer local-identity mode)
python scripts/check_hygiene.py
python scripts/check_hygiene.py --check-local-identity

# 4. Run full automated unit test suite (standard-library unittest)
python -m unittest discover -s tests -v
```

---

## Repository Layout

- [`DIAGNOSTICS_REPORT.md`](DIAGNOSTICS_REPORT.md) — Complete quantitative failure-mode catalog with embedded figures and exact tables matching `results/diagnostics_report.json`.
- [`docs/inference_provenance.md`](docs/inference_provenance.md) — Exact `google/cellgemma-e4b` HuggingFace commit SHA (`6212145e0131d3744171739ea5232afc6aaa7c76`), `ExpressionDecoder` architecture, `vLLM`/`torch` setups, verbatim prompt templates, and per-round decoding parameters.
- [`docs/inference_guardrails.md`](docs/inference_guardrails.md) — Pure engineering guardrails for running and evaluating `google/cellgemma-e4b`.
- [`data/MANIFEST.json`](data/MANIFEST.json) & `data/raw/` — SHA-256-verified raw execution logs (`25` files, pre-computed summaries stripped), raw control expression matrices (`10` files), and pure experimental `Tahoe-100M` DE tables (`5` files).
- `src/cellgemma_diagnostics/` — Exact pure-Python statistics (`stats.py`, no `scipy` dependency) and 7 independent diagnostic auditors.
- `results/diagnostics_report.json` & `results/tables/` — Canonical machine-readable metrics and 17 CSV tables recomputed directly from `data/raw/`.
- `figures/` — 6 metadata-stripped diagnostic PNGs (`fig1`–`fig6`).
- `tests/` — Stats primitive & deterministic recomputation tests (`test_recomputation.py`), portable static zero-PII & PNG-header tests (`test_zero_pii.py`), and claim-framing hygiene tests (`test_scope_hygiene.py`).

---

## Data Sources, Model & Licenses

- **Code & Diagnostic Artifacts (this repository):** [MIT License](LICENSE.md) (`Copyright (c) 2026 nminusonee`).
- **Model Under Audit — `google/cellgemma-e4b`:** Google DeepMind, released under **Apache 2.0** ([HuggingFace model card](https://huggingface.co/google/cellgemma-e4b), exact `main` commit `6212145e0131d3744171739ea5232afc6aaa7c76`, `2026-12-01`). Includes pretrained `ExpressionDecoder` checkpoints (`tahoe`, `k562`, `dong`), `kg_sentences.json`, and `controls_sample.json`.
- **Small-Molecule Ground Truth & Control Matrices — `Tahoe-100M` (`tahoebio/Tahoe-100M`):** Released under **CC0 1.0 Universal** (public domain). Derived pseudobulked DMSO control profiles (`data/raw/controls/tahoe_*.json`, PB20, `target_sum = 1543.0`) and differential-expression tables (`data/raw/ground_truth/tahoe_*.json`) originate from `tahoebio/Tahoe-100M`. Please cite the Tahoe-100M preprint (Zhang et al., 2025) when referencing `Tahoe-100M` data.
- **`CD8+` T-Cell Control Matrix — `10x Genomics PBMC3k`:** *3k PBMCs from a Healthy Donor* (10x Genomics), licensed under **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**. The file [`data/raw/controls/dong_pbmc3k_cd8_pb15.json`](data/raw/controls/dong_pbmc3k_cd8_pb15.json) was modified from the original dataset by filtering to `CD8+` T cells, aggregating into `10` 15-cell pseudobulks (PB15), library-size normalizing (`target_sum = 5000.0`), and applying `log1p`.
- **Decoder Reference Corpora:** `k562` `ExpressionDecoder` derives from Replogle et al. (2022) CRISPRi Perturb-seq (`K562`, DepMap/CCLE `ACH-000551`); `dong` `ExpressionDecoder` derives from Dong et al. cytokine-stimulated T-cell perturbation data.
