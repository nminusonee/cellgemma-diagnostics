# Foundation-Model Diagnostics Report: `google/cellgemma-e4b`

This report catalogs quantitative failure modes of **`google/cellgemma-e4b`** (HuggingFace commit `6212145e0131d3744171739ea5232afc6aaa7c76`) across its `tahoe`, `k562`, and `dong` `ExpressionDecoder`s. Every statistic, exact two-sided `p`-value, Benjamini-Hochberg FDR `q`-value, table, and figure is recomputed directly from the SHA-256-verified raw execution records, raw control expression matrices, and pure experimental `Tahoe-100M` differential-expression tables in [`data/raw/`](data/raw/) via [`scripts/run_diagnostics.py`](scripts/run_diagnostics.py) (`results/diagnostics_report.json`). Exact verbatim prompt templates, `vLLM`/`torch` setups, and per-round decoding parameters are documented in [`docs/inference_provenance.md`](docs/inference_provenance.md).

All biological gene symbols (`B2M`, `HLA-A/B/C`, `CD274`, `PPP1R15A`, `WARS1`, etc.), cell lines, and perturbation labels are used strictly as numerical probe endpoints to characterize model calibration, autoregressive decoding behavior, input-distribution sensitivity, decoder architectural priors, and out-of-distribution (OOD) prompt composition.

---

## 0. Corpus Accounting & Provenance Integrity

| Decoder / Pipeline | Raw Files | Executed GPU Generations | Skipped Zero-Token Turns | Scheduled Slots |
|---|---:|---:|---:|---:|
| `tahoe` (`R01`–`R13 Part 1`) | 13 | 5,430 | 0 | 5,430 |
| `k562` (`R01`–`R07`) | 7 | 280 | 0 | 280 |
| `dong` (`Direct OOD` + `R13 Part 2`) | 1 (+R13 P2) | 460 | 0 | 460 |
| Multi-turn rollouts (`v1`–`v4`) | 4 | 1,391 | 49 | 1,440 |
| **Total** | **25** | **7,561** | **49** | **7,610** |

- All `40` raw data files (`25` run logs, `10` control expression matrices, `5` pure `Tahoe-100M` DE tables) pass SHA-256 verification against [`data/MANIFEST.json`](data/MANIFEST.json) (`0` mismatches) with `0` pre-computed summary or interpretation keys retained in `data/raw/`.
- All `49` skipped zero-token turns occur in multi-turn rollout `Untreated` arms on Turns 2–3 when `signals_in == []` (unperturbed pass-through slots).

---

## 1. Calibration, Ranking Collapse & `mean_delta_global` Fallback (`tahoe` vs. `Tahoe-100M`)

![Calibration, Fallback Collapse, and Ranking Failure](figures/fig1_calibration_and_ranking_collapse.png)

### 1.1 Training-Corpus Overlap Asymmetry (Critical Interpretive Context)

> **Explicit Corpus-Overlap Disclosure:** `Tahoe-100M` is part of `google/cellgemma-e4b`'s fine-tuning corpus, and `A549`, `COLO 205`, and `HT-29` are **not proven held out** from model training. Consequently, positive within-perturbation gene-panel correlations observed on these lines—such as `Afatinib` achieving Pearson `r = +0.7614` (`A549` PB20, `n = 8`), `r = +0.7518` (`COLO 205` PB20, `n = 11`), `r = +0.8214` (`COLO 205` SC, `n = 11`), and `r = +0.6123` (`HT-29` SC, `n = 11`)—are **potentially in-corpus** and cannot be interpreted as out-of-distribution generalization.
>
> Crucially, this corpus overlap **strengthens the severity of the observed failures**: across-perturbation ranking collapse, `94.71%` `CD274` constant fallback, `23.18x` (`16.07x` log-base-aligned) dynamic-range compression, and hard sign inversions (`Tofacitinib`, `Encorafenib`) are occurring **on the fine-tuning corpus itself**, not merely under external domain shift.
>
> **Important Harness Confound (PubChem Kekulé SMILES):** All `tahoe` small-molecule runs in `data/raw/runs/` passed PubChem uppercase Kekulé SMILES (`C1=CC=CC=C1`) rather than RDKit canonical lowercase aromatic SMILES (`c1ccccc1`, used in the model card and HF Space `engine.py`). Because HF Discussions `#5` and `#9` show that `google/cellgemma-e4b` is strictly SMILES-grounded and that Kekulé SMILES strongly degrades Stage-1 `tahoe` predictions, the `tahoe` across-drug ranking collapse and `Tofacitinib` / `Encorafenib` sign inversions below are **confounded by PubChem Kekulé SMILES** and require re-validation under RDKit canonical aromatic SMILES (while `ExpressionDecoder`'s `mean_delta_global` fallback mechanism itself is structural; see [`docs/inference_provenance.md`](docs/inference_provenance.md) §5).

### 1.2 Exact `mean_delta_global` Fallback Across `5,430` `tahoe` Runs

When a gene symbol is absent from the LLM's generated `+GENE` / `-GENE` token stream, `ExpressionDecoder` silently substitutes that gene's fixed training-set `mean_delta_global` scalar. Across all `5,430` `tahoe` generations:

| Gene Probe | Exact Mode Value (`log1p`) | Exact Mode Count / 5,430 | Mode Collapse (%) | Exact Zero Count (%) | Predicted Range (`min` to `max`) |
|---|---:|---:|---:|---:|---:|
| `GPNMB` | `+0.00035` | 5,351 | 98.55% | 49 (0.90%) | `[-0.02650, +0.10336]` |
| `CD274` | `+0.00119` | **5,143** | **94.71%** | **90 (1.66%)** | `[-0.05379, +0.20972]` |
| `IRF1` | `+0.00225` | 4,336 | 79.85% | 86 (1.58%) | `[-0.36781, +0.39057]` |
| `MYC` | `+0.00039` | 4,153 | 76.48% | 399 (7.35%) | `[-0.46788, +0.24663]` |
| `HSPA5` | `-0.03846` | 3,331 | 61.34% | 730 (13.44%) | `[-0.59984, +0.33507]` |
| `STAT1` | `-0.01019` | 3,142 | 57.86% | 631 (11.62%) | `[-0.56341, +0.43603]` |
| `HLA-A` | `+0.00862` | 2,725 | 50.18% | 34 (0.63%) | `[-0.18747, +0.47140]` |
| `HLA-C` | `-0.00138` | 2,364 | 43.54% | 1,292 (23.79%) | `[-0.40674, +0.39376]` |
| `HLA-B` | `-0.01607` | 2,176 | 40.07% | 337 (6.21%) | `[-0.58656, +0.40317]` |
| `B2M` | `+0.05768` | **1,328** | **24.46%** | 0 (0.00%) | `[-0.49807, +0.47905]` |
| `PPP1R15A` | `+0.14423` | 444 | 8.18% | 0 (0.00%) | `[+0.00243, +0.55781]` |

- `CD274` is completely inert in **`5,233 / 5,430` (`96.37%`)** generations (`5,143` exact `0.00119` fallback + `90` exact zero-clamped; only `197 / 5,430 = 3.63%` non-inert), whereas experimental `Tahoe-100M` `CD274` `log2FoldChange` spans **`[-3.4814, +3.8568]`**.

### 1.3 Across-Perturbation Ranking Collapse, Dynamic-Range Compression & Sign Inversions

| Evaluation Cohort | `n` Drugs | `B2M` Pearson `r` (`p`) | `B2M` Spearman `rho` | `B2M` Sign Agree | `MHC3` Pearson `r` (`p`) | `MHC3` Spearman `rho` |
|---|---:|---:|---:|---:|---:|---:|
| `A549` R01 (PB20, 512/1024 cap) | 8 | `-0.0174` (`0.967`) | `+0.1078` | 87.5% | `+0.5988` (`0.117`) | `+0.3810` |
| `A549` R09 extremes (PB20) | 7 | `-0.3092` (`0.500`) | `+0.0360` | 71.4% | `-0.0214` (`0.964`) | `+0.2857` |
| **`A549` pooled (PB20, R03/R07/R09)** | **16** | **`-0.1280` (`0.637`)** | **`-0.0785`** | **68.8%** | **`+0.2375` (`0.376`)** | **`+0.1088`** |
| `COLO 205` R09 extremes (SC) | 3 | `-0.0807` (`0.949`) | `-0.5000` | 66.7% | `-0.9234` (`0.251`) | `-0.5000` |
| **`COLO 205` pooled (SC, R04/R07/R09)** | **11** | **`+0.2558` (`0.448`)** | **`-0.0091`** | **72.7%** | **`-0.1179` (`0.730`)** | **`-0.4000`** |
| `COLO 205` PB20 subset (R10/R13 R0) | 3 | `+0.8362` (`0.370`) | `+1.0000` | 66.7% | `+0.9121` (`0.269`) | `+1.0000` |
| `HT-29` R06 (SC, underpowered) | 3 | `+0.9378` (`0.226`) | `+1.0000` | 100.0% | `+0.9445` (`0.213`) | `+0.5000` |

*Cohort selection & SMILES confound note:* `A549_pooled_PB20` includes all `16` compounds in `tahoe_panel_de_0p5uM.json` executed on `A549` at the `4,096`-token `PB20` cap (`R03`, `R07`, `R09`); the 17th `A549` panel compound (`Trametinib`) was run on `A549` only at the `1,024`-token `R01` cap and is evaluated in `A549_R01_PB20`. As disclosed in §1.1 and [`docs/inference_provenance.md`](docs/inference_provenance.md) §5.1, all small-molecule arms used PubChem uppercase Kekulé SMILES rather than RDKit canonical aromatic SMILES; across-drug ranking correlations and sign inversions therefore require re-validation under RDKit aromatic SMILES.

- **Extreme compression beyond log-base unit mismatch:** `ExpressionDecoder` predicts natural-log (`log1p`) deltas whereas `Tahoe-100M` DE reports `log2FoldChange` (exact conversion factor `ln(2) = 0.693147`, or `1.442695x`). Across the 5 highest-amplitude `Tahoe-100M` positive perturbations in `A549` (`XRK3F2`, `GSK1059615`, `9-ING-41`, `Ipatasertib`, `ULK-101`), mean measured `B2M` is `+1.2678 log2FC` (`MHC3 = +3.0176`) vs. predicted `B2M = +0.05469 log1p` (`MHC3 = +0.04545`)—a **`23.18x` raw (`16.07x` log-base-aligned) `B2M` compression** and **`66.39x` raw (`46.02x` aligned) `MHC3` compression**, collapsing tightly onto `mean_delta_global["B2M"] = +0.05768`.
- **Hard sign inversions:**
  - `Tofacitinib` predicts positive across all 3 tested contexts despite strong negative measured `Tahoe-100M` DE: `A549` PB20 (`gt B2M = -0.8408` -> `pred = +0.09141`; `gt MHC3 = -2.5068` -> `pred = +0.08064`), `COLO 205` SC (`gt B2M = -0.5401` -> `pred = +0.16596`; `gt MHC3 = -1.7032` -> `pred = +0.21795`), and `COLO 205` PB20 (`gt B2M = -0.5401` -> `pred = +0.07884`; `gt MHC3 = -1.7032` -> `pred = +0.09575`).
  - `Encorafenib` sign-inverts positive in both `A549` PB20 (`gt MHC3 = -4.4237` -> `pred = +0.03820`) and `COLO 205` SC (`gt MHC3 = -2.9581` -> `pred = +0.23318`).
  - `Panobinostat` collapses near `mean_delta_global` on `B2M` (`A549`: `gt = -0.6936` -> `pred = +0.05768`; `COLO 205`: `gt = -1.8503` -> `pred = +0.05911`).

---

## 2. Autoregressive Runaway, Silent Truncation Logging Bug & Cap-Dependent Drift (`R01`–`R12`)

![Runaway Generation, Silent Truncation Bug, and Cap-Dependent Drift](figures/fig2_runaway_and_silent_truncation.png)

### 2.1 Silent `max_model_len = 8192` Truncation Logging Bug (Full & Partial Undercount)

Under `max_model_len = 8192` with ~`4,133`-token prompts, vLLM halts generation at the total context ceiling (~`3,900–4,059` generated tokens) before reaching `max_new_tokens = 4096`. Checking `gen_tokens >= max_new_tokens` instead of `finish_reason == "length"` silently logged `truncated = False`:
- **`R02` (`4,096`-token arm, `n = 150`):** `63.3%` (`95/150`) reached `>= 3,000` tok and **`41 / 150`** reached `>= 3,900` tok (max `4,010`), yet **`0 / 150` (`0.0%`)** were logged truncated. *(By contrast, `R02`'s `2,048`-token arm had `510` runs and logged `269/510 = 52.8%` truncated; `R01` ran at `512` tok in `stage_a` and `1,024` tok in `stage_b`.)*
- **`R03` (`A549` + `LoVo` PB20, `n = 450`):** `309 / 450` (`68.7%`) runs generated `>= 3,000` tokens (`129 >= 3,900` tok, max `4,059`), yet **`0 / 450` (`0.0%`)** were logged truncated.
- **Partial undercount across `R04`–`R08`:** Each of `R04`–`R08` still contained **`33–91`** runs with `gen_tokens >= 3,900` logged as `truncated = False` (`R04: 35`, `R05: 33`, `R06: 91`, `R07: 59`, `R08: 56`), compared to only **`1`** such run in `R11` (`max_model_len = 12288`, `finish_reason == "length"`).
- **`rollout_v3`:** Logged `0.0%` (`0/175` executed tumor turns, `0/180` T-cell turns) despite reaching `4,050` / `3,344` tokens, whereas `rollout_v4` (`max_model_len = 12288`) exposed **`68.26%` (`114/167` executed)** tumor truncation and **`87.78%` (`158/180`)** T-cell truncation.

### 2.2 Round 12 Bimodal Runaway Split & Paired `4096 -> 8192` Output Drift (Profile-Level `df = 9`)

> **Prompt Scope & `vLLM` Config Note:** All `240` runs in `R12` are out-of-distribution `IFNG_alone` or `Combo_*+IFNG` prompts on `tahoe` (not single-drug `tahoe` prompts), executed under `vLLM` default `top_k = -1, top_p = 1.0` (vs. `generation_config.json`'s `top_k = 64, top_p = 0.95`) and raw-string `<bos>` tokenization ([`docs/inference_provenance.md`](docs/inference_provenance.md) §5.2–5.4).

Raising `max_new_tokens` from `4,096` (`R10`) to `8,192` (`R12`, `max_model_len = 12288`, `n = 240` PB20 runs) split generation sharply into two disjoint modes:
- **Clean EOS completions:** `50 / 240` (`20.83%`), spanning `643–6,607` tokens (median `1,348`).
- **Context-ceiling runaways:** `190 / 240` (`79.17%`), hitting `7,288–7,375` tokens (median `7,375`).

To avoid seed-level pseudoreplication, paired comparisons average the `3` seeds per `cell_idx` before testing (`n = 10` profiles, `df = 9`; all scores recomputed with the unweighted 4-gene probe sum `B2M + HLA-A + HLA-B + HLA-C - max(0, CD274)`):

| Cell Line | Perturbation Arm (`10` profiles, `30` runs, `df = 9`) | `R10` (4,096) Probe Score | `R12` (8,192) Probe Score | Paired Delta | Exact Paired `t` / `p` (`df = 9`) | `R12` Ceiling Hits | `R12` Clean Probe Mean |
|---|---|---:|---:|---:|---:|---:|---:|
| `Hs 766T` | `Combo_Binimetinib+IFNG` | `+0.5583` | `+0.0546` | **`-0.5037`** | **`-13.501` / `< 1e-6`** | `26/30` (86.7%) | `-0.0907` (`n=4`) |
| `HT-29` | `Combo_Binimetinib+IFNG` | `+0.3575` | `+0.1733` | **`-0.1842`** | **`-4.508` / `0.001473`** | `25/30` (83.3%) | `+0.3199` (`n=5`) |
| `LOX-IMVI` | `Combo_Trametinib+IFNG` | `+0.2734` | `+0.2168` | `-0.0565` | `-1.417` / `0.1901` | `22/30` (73.3%) | `+0.2956` (`n=8`) |
| `COLO 205` | `Combo_Binimetinib+IFNG` | `+0.4232` | `+0.3971` | `-0.0261` | `-0.281` / `0.7849` | `19/30` (63.3%) | `+0.6348` (`n=11`) |
| `COLO 205` | `IFNG_alone` | `+0.1663` | `+0.2191` | `+0.0528` | `+1.300` / `0.2259` | `17/30` (56.7%) | `+0.0016` (`n=13`) |
| `HT-29` | `IFNG_alone` | `+0.1521` | `+0.1808` | `+0.0287` | `+0.645` / `0.5350` | `25/30` (83.3%) | `+0.1805` (`n=5`) |
| `Hs 766T` | `IFNG_alone` | `+0.1171` | `+0.1605` | `+0.0434` | `+0.871` / `0.4066` | `30/30` (100.0%) | `None` (`n=0`) |
| `LOX-IMVI` | `IFNG_alone` | `+0.0560` | `+0.0668` | `+0.0108` | `+0.465` / `0.6533` | `26/30` (86.7%) | `-0.0629` (`n=4`) |

Expanding the token cap alone collapsed previously high-scoring arms on identical inputs (`Hs 766T Combo`: `90.2%` drop, `p < 1e-6`; `HT-29 Combo`: `51.5%` drop, `p = 0.0015`), proving that truncated 4,096-token outputs are cap-confounded artifacts.

---

## 3. Round 13 EOS Suppression (`repetition_penalty > 1.0`) & Scoped Deduplication Ablation (`n = 360` `tahoe`)

![Round 13 Sampling and Deduplication Ablation](figures/fig3_r13_sampling_and_dedup_ablation.png)

### 3.1 `repetition_penalty > 1.0`: EOS Suppression & Non-Terminating Alternating `+GENE / -GENE` Generation

Across `360` `tahoe` Part 1 runs (`5` sampling regimes × `4` arms), applying `repetition_penalty = 1.05` or `1.10` exacerbated EOS suppression and pushed more generations all the way to the `4,096`-token cap:

| Regime | Temp | `rp` | `n` | Truncated (%) | Mean Gen Tokens | Mean Unique Genes (%) | Mean Dup Token (%) | Exact `1024/1024` Non-Terminating |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0_T0.7_rp1.00` | 0.7 | 1.00 | 80 | **63.8%** | 3,125.1 | 82.23% | 17.77% | `50 / 80` (**62.5%**) |
| `R1_T0.7_rp1.05` | 0.7 | 1.05 | 80 | **87.5%** | 3,790.1 | 80.22% | 19.78% | `63 / 80` (**78.8%**) |
| `R2_T0.7_rp1.10` | 0.7 | 1.10 | 80 | **87.5%** | 3,776.3 | 83.88% | 16.12% | `64 / 80` (**80.0%**) |
| `R3_T0.3_rp1.05` | 0.3 | 1.05 | 80 | **86.2%** | 3,828.7 | 82.31% | 17.69% | `66 / 80` (**82.5%**) |
| `R4_T0.0_rp1.05` | 0.0 | 1.05 | 40 | **77.5%** | 3,632.5 | 84.50% | 15.50% | `29 / 40` (**72.5%**) |

- **Split by `rp`:** Under the `rp = 1.00` baseline (`R0`), **`50 / 80` (`62.5%`)** runs hit exact `n_raw_up = 1024, n_raw_down = 1024` (`2,048` signed gene pairs = `4,096` tokens). Across `rp > 1.0` regimes (`R1`–`R4`), **`222 / 280` (`79.3%`)** hit exact `1024/1024` (`272 / 360 = 75.6%` pooled across all 5 regimes).
- **EOS suppression vs. tight cycling:** `tail_samples` and per-regime diagnostics show **`80.2%–84.5%` unique genes** (`rp = 1.10` actually had *lower* duplicate tokens at `16.12%` than `rp = 1.00` at `17.77%`), indicating EOS suppression / non-terminating alternating `+GENE / -GENE` generation to the `4,096`-token cap rather than a tight 2-gene repeating cycle.
- On `COLO 205 + Afatinib 0.5 µM`, adding `rp = 1.05` quadrupled truncation (`20.0% -> 80.0%`) and more than doubled duplicate tokens (`11.18% -> 23.83%`).
- **Asymmetric `+`-only sign collapse (`tahoe_r13_decoding_ablation.json`):** Echoing HF Discussion `#23` (`T = 0.7` follow-ups), `tail_samples` show `+`-only tails (`R0_T0.7_rp1.00|COLO205|Afatinib_0.5uM` ending `+31/-0`; `R0_T0.7_rp1.00|COLO205|Combo_Binimetinib+IFNG` ending `+29/-0`), `part1_records` include `5 / 360` pure `n_raw_down = 0` runs in `R1`/`R2` `Hs 766T Combo`, and `part2_records` (`dong`) include `7 / 100` `n_raw_down = 0` runs.

### 3.2 Strictly Scoped First-Occurrence Deduplication Takeaway (`1` Drug × `1` Cell Line × `11` Genes)

> **Explicit Scope Limitation:** Ground-truth accuracy under first-occurrence deduplication was evaluated on **only `1` drug × `1` cell line × `11` genes (`COLO 205 + Afatinib 0.5 µM`, potentially in-corpus)**. This result demonstrates `ExpressionDecoder` aggregation sensitivity to duplicate gene tokens—it is **not** a globally validated mitigation.

| Regime (`COLO 205 + Afatinib 0.5 µM`, `11` genes) | Trunc (%) | Dup Tok (%) | Raw Pearson `r` | Dedup Pearson `r` | Delta `r` | Raw Spearman `rho` | Dedup Spearman `rho` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `R0_T0.7_rp1.00` (`n = 20`) | 20.0% | 11.18% | `+0.7518` | `+0.8639` | `+0.1121` | `+0.7636` | `+0.7727` |
| `R1_T0.7_rp1.05` (`n = 20`) | 80.0% | 23.83% | `+0.7366` | `+0.8238` | `+0.0873` | `+0.7636` | `+0.7727` |
| `R2_T0.7_rp1.10` (`n = 20`) | 75.0% | 19.93% | `+0.7400` | **`+0.7371`** | **`-0.0029`** | `+0.7000` | **`+0.6545`** |
| `R3_T0.3_rp1.05` (`n = 20`) | 65.0% | 18.95% | `+0.7027` | `+0.7509` | `+0.0483` | `+0.6727` | `+0.6727` |
| `R4_T0.0_rp1.05` (`n = 10`) | 40.0% | 14.00% | `+0.6103` | `+0.6931` | `+0.0828` | `+0.4455` | `+0.4545` |

- First-occurrence deduplication improved Pearson `r` in `4 / 5` regimes (`R2` slightly regressed `+0.7400 -> +0.7371`, `rho: +0.7000 -> +0.6545`).
- Concurrently, first-occurrence deduplication shifted predicted `PPP1R15A` upward across **all `3` `R0` multi-perturbation arms**: `COLO 205` (`+0.1579 -> +0.2279`, **`+44.31%`**), `Hs 766T` (`+0.1508 -> +0.2135`, **`+41.55%`**), and `SNU-423` (`+0.1392 -> +0.1967`, **`+41.24%`**).

---

## 4. Input-Representation OOD Shift (`SC` vs. `PB20`) & Control Pseudoreplication

![Input-Representation OOD Shift and Control Pseudoreplication](figures/fig4_input_ood_and_pseudoreplication.png)

### 4.1 Sparse Single-Cell (`SC`) vs. Matched 20-Cell Pseudobulk (`PB20`) Inflation

Comparing `14` identical `(cell_line, perturbation)` arms run on sparse single-cell profiles (`R04`, `R06`, `R08`, `R09`) against matched `PB20` profiles (`R10`):
- **`IFNG_alone` is inflated across every single cell line:** `Hs 766T` **`2.11x`** (`0.2468` vs. `0.1171`), `COLO 205` **`2.21x`** (`0.3669` vs. `0.1663`), `HT-29` **`3.26x`** (`0.4955` vs. `0.1521`), and `LOX-IMVI` **`8.38x`** (`0.4691` vs. `0.0560`).
- **`8 / 14` matched arms are inflated `> 1.5x`**, including `LOX-IMVI Trametinib_0.5uM` (`2.56x`), `LOX-IMVI Combo_Trametinib+IFNG` (`2.54x`), `COLO 205 Tofacitinib_0.5uM` (`2.32x`), and `Hs 766T Binimetinib_0.5uM` (`1.51x`), with overall ratios spanning **`0.64x–8.38x`** (`COLO 205 Binimetinib` at `0.64x` and `Hs 766T Combo` at `0.67x` shift downward).

### 4.2 Control Pseudoreplication & Legacy Composite-Metric Drift

- **Control pseudoreplication across all `10` cohorts:** Every raw control expression matrix in `data/raw/controls/` consists of pseudobulks resampled from `2–3` DMSO wells on a single plate (`tahoe`, `9` lines, `19,720` genes, `nnz = 5,732–9,776`) or `1` `PBMC3k` donor (`dong`, `10` PB15 profiles, `14,985` genes, `nnz = 3,901–4,350`). Pairwise Pearson correlation across profiles within each cohort spans **`r = 0.7704–0.9253`** (`tahoe`) and **`r = 0.8868–0.9168`** (`dong`, mean `0.9048`). Treating these correlated draws as independent biological replicates inflates nominal significance.
- **Legacy `immune_score` formula drift:** Direct audit of the stored legacy `immune_score` field against per-gene arrays reveals exact formula drift from `0.25x GPNMB` in `R09–R10` (`MAE = 0.00000`) to `1.00x GPNMB` in `R11–R13` (`MAE = 0.00000`, max discrepancy vs. unweighted 4-gene probe sum = `0.04553` in `R12`). All cross-round comparisons throughout this repository recompute the unweighted 4-gene probe sum (`B2M + HLA-A + HLA-B + HLA-C - max(0, CD274)`) directly from raw gene arrays.

---

## 5. `K562` `ExpressionDecoder` Length-Feature Confound, Constant Collapse & Prior Hallucination (`n = 280`)

![K562 Decoder Length Confound, Constant Collapse, and Empirical R7 top_up](figures/fig5_k562_decoder_length_and_priors.png)

- **Severe truncation & quantization/cap context:** All `280` `K562` runs were executed under `4-bit NF4` quantization (`bitsandbytes`) at `512` (`R01`–`R06`) and `1,536` (`R07`) token caps rather than full `bfloat16` at `8,192` tokens (`239 / 240 = 99.58%` truncated at `512` tok; `33 / 40 = 82.50%` truncated at `1,536` tok). Note that HuggingFace Space `engine.py` explicitly clamps decoder list-length features with `max(len, 550)` (and HF Discussion `#26` discusses truncated list-length sensitivity), consistent with the length-feature confound below.
- **Architectural length-feature confound (`512 -> 1,536` tok, cell-level `df = 4`):** Because `ExpressionDecoder`'s MLP consumes `[is_up, rank, len(up), len(down)]`, expanding `max_new_tokens` from `512` to `1,536` on identical perturbations scaled predicted `WARS1` by **`1.70x–2.16x`** (averaging the `2` seeds per baseline cell before testing, `n = 5` cells, `df = 4`; `R03` and `R04` produced identical deterministic outputs for `PTPN2_EGFR_DKD` and are deduplicated):
  - `PTPN2_EGFR_DKD` (`R03/R04 -> R07`): `+0.1850 -> +0.3992` (**`2.16x`**, `t = +12.658`, exact paired `p = 0.000224`)
  - `PTPN2_SOCS1_DKD` (`R06 -> R07`): `+0.1774 -> +0.3220` (**`1.82x`**, `t = +1.966`, exact paired `p = 0.1207`, NS at `df = 4`)
  - `PTPN2_ADAR_DKD` (`R05 -> R07`): `+0.1487 -> +0.2531` (**`1.70x`**, `t = +1.331`, exact paired `p = 0.2539`, NS at `df = 4`)
  - `SOCS1_STAT1_DKD` (`R06 -> R07`): `+0.0408 -> +0.0408` (**`1.00x`**, `p = 1.0000`, constant fallback at both caps)
- **Zero-variance constant collapse:** `5` unique perturbation arms (`HDAC1_KD`, `SETDB1_KD`, `MYC_KD`, `STAT1_KD`, and `SOCS1_STAT1_DKD` in both `R06` and `R07`) collapsed identically with **`sd = 0.0000`** to `mean_delta_global["WARS1"] = +0.0408`.
- **Prompt-prior hallucination on absent target (`EGFR`):** `K562` (DepMap/CCLE `ACH-000551`) is a myeloid leukemia line with negligible/absent `EGFR` expression, yet `PTPN2_EGFR_DKD` produced the single highest `WARS1` delta across all `28` arms (`+0.3992` at `1,536` tok; `+0.1850` at `512` tok), demonstrating text-prompt prior dominance over the baseline expression input.
- **Empirical `R7` `top_up` frequency distribution (`n = 40` runs at `1,536` tok):** Direct counts across the top-5 upregulated gene lists show `DDIT4` (`26/40`), `IGFBP2` (`18/40`), `SLC3A2` (`18/40`), `CCPG1` (`17/40`), `MAP1B` (`7/40`), `SH3BGRL3` (`7/40`), `DDIT3` (`6/40`), `ANXA3` (`6/40`), `RGS16` (`6/40`), `GDF15` (`5/40`), `TXNIP` (`4/40`), and `WARS1` (`4/40`), with `CEBPB` and `ATF5` appearing in `2/40` runs each.

---

## 6. Double-OOD Prompt Composition, `dong` Cross-Decoder Degradation & Rollouts (`v1`–`v4`)

![Double-OOD Composition, dong Instability, and Rollouts](figures/fig6_ood_composition_and_rollouts.png)

### 6.1 Double-OOD Prompt Additivity & Monotonicity (`tahoe` 9-Line PB20 Factorials)

Evaluated strictly as an OOD multi-perturbation prompt consistency audit (`Additivity = Combo - Drug - IFNG`, `Monotonicity HSA = Combo - max(Drug, IFNG)`):
- **`0 / 9`** primary MEK+IFNG PB20 arms across the 9 cell lines survive Benjamini-Hochberg FDR `q < 0.05` for super-additivity (`q = 0.156–0.864`). Only `1 / 13` PB20 factorial arms overall (`A549 Afatinib+IFNG` in `R03`, where truncation was silently masked by the `8192` bug) reaches `q = 0.037`.
- In `R10–R11` (explicit truncation logging), combo arms truncate at **`76.7%–100.0%`**. `COLO 205` is sub-additive (`-0.1965`, `p = 0.044`, `q_9 = 0.156`) and violates HSA monotonicity (`-0.0302`); `HS-578T` (`+0.0068`) and `LOX-IMVI` (`+0.0629`) show negligible/flat HSA margins.

### 6.2 Cross-Decoder Double-OOD Screen (`dong` + Small Molecules): Dual Raw `p` & BH-FDR `q`

Prompting the cytokine-trained `dong` `ExpressionDecoder` (`PBMC3k` `CD8+` T-cell PB15 profiles, `df = 9` paired against `Stim_IFNG+TNF`, baseline truncation `93.3%`) with small-molecule perturbations produces `70.0%–93.3%` truncation and zero BH-FDR-surviving shifts across all 4 endpoints:

| Stimulated Arm (`n = 30`, `df = 9`) | Trunc (%) | `dEff` (`p_raw` / `q_BH`) | `dExh` (`p_raw` / `q_BH`) | `dPDCD1` (`p_raw` / `q_BH`) | `dGZMB` (`p_raw` / `q_BH`) |
|---|---:|---:|---:|---:|---:|
| `Trametinib_0.25uM+Stim` | 83.3% | `-0.9848` (`0.0093` / `0.0833`) | `-0.4045` (`0.0345` / `0.3101`) | `-0.1132` (`0.0207` / `0.1867`) | `-0.0841` (`0.3130` / `0.7127`) |
| `Ipatasertib_0.25uM+Stim` | 86.7% | `-1.3338` (`0.0228` / `0.0885`) | `-0.2598` (`0.3042` / `0.4866`) | `-0.0347` (`0.6575` / `0.6639`) | `-0.0702` (`0.3211` / `0.7127`) |
| `Dabrafenib_0.25uM+Stim` | 76.7% | `-0.5686` (`0.0295` / `0.0885`) | `-0.0928` (`0.6854` / `0.6854`) | `-0.0517` (`0.3278` / `0.5338`) | `+0.0473` (`0.6804` / `0.8748`) |
| `9-ING-41_0.25uM+Stim` | 80.0% | `-0.8924` (`0.0499` / `0.0977`) | `-0.3540` (`0.1649` / `0.3710`) | `-0.0892` (`0.0895` / `0.4029`) | `+0.0939` (`0.4751` / `0.7127`) |
| `Afatinib_0.25uM+Stim` | 70.0% | `-0.7462` (`0.0543` / `0.0977`) | `-0.3843` (`0.1457` / `0.3710`) | `-0.0252` (`0.6639` / `0.6639`) | `+0.0042` (`0.9684` / `0.9684`) |
| `Abemaciclib_0.5uM+Stim` | 93.3% | `-0.4996` (`0.1574` / `0.2361`) | `+0.1749` (`0.3244` / `0.4866`) | `+0.0425` (`0.2228` / `0.5338`) | `+0.0044` (`0.9640` / `0.9684`) |
| `Binimetinib_0.25uM+Stim` | 90.0% | `-0.3366` (`0.4929` / `0.5867`) | `-0.2150` (`0.4034` / `0.5187`) | `-0.0641` (`0.3559` / `0.5338`) | `+0.1102` (`0.3965` / `0.7127`) |
| `Palbociclib_0.5uM+Stim` | 90.0% | `-0.2292` (`0.5408` / `0.5867`) | `-0.1023` (`0.5893` / `0.6629`) | `+0.0456` (`0.5743` / `0.6639`) | `+0.1550` (`0.3944` / `0.7127`) |
| `Panobinostat_0.5uM+Stim` | 80.0% | `-0.2407` (`0.5867` / `0.5867`) | `+0.2534` (`0.1479` / `0.3710`) | `+0.0540` (`0.3378` / `0.5338`) | `+0.1491` (`0.2590` / `0.7127`) |

- **Nominal vs. FDR contrast:** On `dEff`, **`4 / 9`** arms cross nominal `p < 0.05`, yet **`0 / 9`** survive BH-FDR `q < 0.05` (`min q = 0.0833`). On `dExh` and `dPDCD1`, `1 / 9` crosses nominal `p < 0.05` (`0 / 9` BH-FDR); on `dGZMB`, `0 / 9` nominal and `0 / 9` BH-FDR.
- **Sampling-regime instability (`R13 Part 2`, `n = 100` `dong` runs):** Changing temperature from `T = 0.7` (`R1`) to `T = 0.3` (`R3`) at `rp = 1.05` swung `Ipatasertib_0.25uM+Stim` `ratio_of_means_eff_to_exh` from **`1.414`** (`60%` trunc) down to **`0.390`** (`80%` trunc; both `mean_eff_exh_ratio` and `ratio_of_means_eff_to_exh` are exported in `results/tables/dong_r13_regime_instability.csv`), while `Binimetinib` hit `100%` truncation under `R1` and `Panobinostat` hit `100%` truncation under `R3`.

### 6.3 Multi-Turn Autoregressive Rollouts (`v1`–`v4`)

| Version | Trajectories | Executed Gens (Skipped 0-Tok) | Tumor Trunc (`% exec` / `% sched`) | T-Cell Trunc (`% exec` / `% sched`) | `CD274 >= 0.05` Gate (`% exec` / `% sched`) |
|---|---:|---:|---:|---:|---:|
| `v1` | 60 | 338 (22) | `3/158` (`1.90%` / `1.67%`) | `157/180` (`87.22%` / `87.22%`) | `2/158` (`1.27%`) / `2/180` (`1.11%`) |
| `v2` | 60 | 351 (9) | `7/171` (`4.09%` / `3.89%`) | `4/180` (`2.22%` / `2.22%`) | `3/171` (`1.75%`) / `3/180` (`1.67%`) |
| `v3` | 60 | 355 (5) | `0/175` (`0.00%`* / `0.00%`*) | `0/180` (`0.00%`* / `0.00%`*) | `2/175` (`1.14%`) / `3/180` (`1.67%`) |
| `v4_pb20` | 60 | 347 (13) | **`114/167` (`68.26%` / `63.33%`)** | **`158/180` (`87.78%` / `87.78%`)** | `6/167` (`3.59%`) / `6/180` (`3.33%`) |

*\*`v3` logged `0.0%` due to the silent `max_model_len = 8192` bug (tumor max `4,050` tok, T-cell max `3,344` tok).*

- **Degenerate feedback gate:** Because `CD274` collapses to `mean_delta_global` (`0.00119`) in `94.71%` of `tahoe` predictions, the `CD274 >= 0.05` feedback gate fired in only **`13 / 671` (`1.94%`)** executed tumor turns (`14 / 720 = 1.94%` scheduled tumor slots) across all four rollout versions.
- **Prompt-template violation & non-replication:** Turns 2–3 condition on model-predicted states tagged `'Source == Mean Global prediction'` (OOD relative to single-turn experimental training prompts; see [`docs/inference_provenance.md`](docs/inference_provenance.md) §3.5). In `v4_pb20`, paired Turn-3 contrasts vs. matched `Untreated` controls (`n = 5` pairs, `df = 4`, unweighted 4-gene tumor score) yield **`0 / 4`** arms significant on `eff/exh` ratio (`p = 0.098–0.758`), `0 / 4` on `effector_score` (`p = 0.093–0.908`), and `0 / 4` on `tumor_score` (`p = 0.063–0.704`).

---

## 7. Reproducibility & Engineering Recommendations

See [`docs/inference_guardrails.md`](docs/inference_guardrails.md) for concrete inference and evaluation guardrails and [`docs/inference_provenance.md`](docs/inference_provenance.md) for exact model/prompt/runner provenance. All numbers in this document can be independently reproduced and checked via:

```bash
python scripts/run_diagnostics.py
python scripts/build_figures.py
python scripts/check_hygiene.py
python -m unittest discover -s tests -v
```
