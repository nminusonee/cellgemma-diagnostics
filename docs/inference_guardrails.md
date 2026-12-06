# Inference Guardrails for `google/cellgemma-e4b`

Engineering checklist derived strictly from raw diagnostic audits (`results/diagnostics_report.json`) across `7,561` executed GPU generations (`5,430` `tahoe`, `280` `k562`, `460` `dong`, `1,391` multi-turn rollout generations). These guardrails address numerical stability, decoding fidelity, input-distribution matching, and evaluation hygiene only.

---

## 1. Context Window & Truncation Detection

- **Set `max_model_len >= 12288` whenever `max_new_tokens >= 4096`.**
  - Under `max_model_len = 8192` with ~`4,133`-token input prompts, vLLM hits the total context ceiling around `4,050–4,059` generated tokens before reaching `max_new_tokens = 4096`.
  - Naive truncation checks (`len(gen_tokens) >= max_new_tokens`) silently fail: `R02_4096` (`41/150 >= 3,900` tok) and `R03` (`309/450 >= 3,000` tok, `129 >= 3,900` tok, max `4,059`) both logged `0.0%` truncated; `R04`–`R08` each silently undercounted `33–91` ceiling runs (`truncated=False` with `gen_tokens >= 3,900`), and `rollout_v3` logged `0.0%` truncated vs. `68.26%` of executed tumor turns (`114/167`) and `87.78%` of T-cell turns (`158/180`) in `rollout_v4`.
- **Always check `finish_reason == "length"` directly** (never rely on token-count threshold comparison alone) and persist `gen_tokens`, `prompt_tokens`, `max_model_len`, and `finish_reason` on every record.
- **Do not assume raising `max_new_tokens` eliminates runaway generation.**
  - Expanding `max_new_tokens` from `4,096` (Round 10) to `8,192` (Round 12, `max_model_len = 12288`) produced a bimodal split: `50 / 240` (`20.8%`) clean EOS completions (`643–6,607` tok, median `1,348`) vs. `190 / 240` (`79.2%`) ceiling hits (`7,288–7,375` tok, median `7,375`).
  - Raising the token cap significantly alters decoded gene amplitudes on identical inputs at profile-level `df = 9` (e.g., `Hs 766T Combo_Binimetinib+IFNG`: `+0.5583 -> +0.0546`, `p < 1e-6`; `HT-29 Combo_Binimetinib+IFNG`: `+0.3575 -> +0.1733`, `p = 0.0015`). Treat any arm with high truncation (`>20%`) as uncalibrated and non-comparable across cap settings.

## 2. Sampling Parameters & Duplicate-Token Handling

- **Keep `repetition_penalty = 1.0`, pass `top_k = 64, top_p = 0.95` (matching `generation_config.json`), and avoid double-`<bos>` tokenization in `vLLM`.**
  - In Round 13 (`360` `tahoe` + `100` `dong` runs), `repetition_penalty = 1.05` or `1.10` aggravated EOS suppression / non-terminating alternating `+GENE / -GENE` generation to the `4,096`-token cap (`~80%–84%` unique genes): **`222 / 280` (`79.3%`)** under `rp > 1.0` vs. **`50 / 80` (`62.5%`)** under `rp = 1.00`, quadrupling `COLO 205 + Afatinib` truncation (`20.0% -> 80.0%`) and doubling duplicate-token rate (`11.18% -> 23.83%`).
  - Lowering temperature (`T = 0.3`, `T = 0.0`) under `rp = 1.05` did not restore EOS termination (`86.2%` and `77.5%` Part 1 truncation) and induced severe regime instability on `dong` (`Ipatasertib` `eff/exh` ratio swung `1.414` under `R1` to `0.390` under `R3`).
  - Pass pre-tokenized `TokensPrompt` with `add_special_tokens=False` (rather than raw strings beginning with literal `<bos>`) and match `generation_config.json` (`top_k = 64, top_p = 0.95`).
- **Always canonicalize small-molecule inputs to RDKit lowercase aromatic SMILES (`c1ccccc1`), not PubChem uppercase Kekulé SMILES (`C1=CC=CC=C1`).**
  - `google/cellgemma-e4b` is strictly SMILES-grounded (HF Discussions `#5`, `#9`); PubChem Kekulé SMILES strongly degrades Stage-1 `tahoe` predictions relative to RDKit aromatic SMILES. Also avoid prepending duplicate gene symbols (`IFNG: `) to `kg_sentences` entries that already start with `IFNG\n`.
- **Log duplicate-token rate, sign-conflict gene count, and raw vs. first-occurrence deduplicated decoder outputs—but do NOT deploy first-occurrence deduplication as an unverified global fix.**
  - Round 13's deduplication accuracy check covers **only `1` drug × `1` cell line × `11` genes (`COLO 205 + Afatinib 0.5 µM`, potentially in-corpus)**.
  - Within that narrow benchmark, first-occurrence deduplication improved Pearson `r` in `4 / 5` regimes (`R0: +0.7518 -> +0.8639`, `R1: +0.7366 -> +0.8238`, `R3: +0.7027 -> +0.7509`, `R4: +0.6103 -> +0.6931`) while slightly regressing `R2` (`+0.7400 -> +0.7371`, Spearman `rho: +0.7000 -> +0.6545`).
  - Simultaneously, first-occurrence deduplication pushed predicted `PPP1R15A` upward by `+41.2%–44.3%` across all `3` `R0` multi-perturbation arms (`COLO 205`, `Hs 766T`, `SNU423`). Treat deduplication as evidence of `ExpressionDecoder` aggregation sensitivity requiring broader multi-drug, multi-line validation before adoption.

## 3. Input Normalization & Representation Matching

- **Match input sparsity and pseudobulk aggregation to the decoder's `bn0` training distribution (`PB20` for `tahoe`, `PB15` for `dong`).**
  - Feeding sparse single-cell (`SC`) profiles to the `tahoe` decoder inflated `IFNG_alone` 4-gene probe sums by `2.11x–8.38x` across four cell lines (`Hs 766T: 2.11x`, `COLO 205: 2.21x`, `HT-29: 3.26x`, `LOX-IMVI: 8.38x`) and inflated `8 / 14` matched arms by `>1.5x` (overall ratio range `0.64x–8.38x`).
- **Never compare runs executed under mismatched input representations (`SC` vs. `PB20`) or mismatched token caps (`512` vs. `1536`, `4096` vs. `8192`).**

## 4. `ExpressionDecoder` Structural Guardrails

- **Monitor exact `mean_delta_global` fallback rates per gene on every screen.**
  - When a gene is absent from the generated `+GENE / -GENE` token sequence, `ExpressionDecoder` silently emits its fixed training-set `mean_delta_global` constant.
  - Across `5,430` `tahoe` runs, `CD274` emitted exact `0.00119` in `5,143 / 5,430` (`94.71%`) runs (plus `90 / 5,430 = 1.66%` zero-clamped -> `96.37%` inert), and `B2M` emitted exact `0.05768` in `1,328 / 5,430` (`24.46%`) runs.
  - Across `K562`, `5` distinct perturbation arms (`HDAC1_KD`, `SETDB1_KD`, `MYC_KD`, `STAT1_KD`, `SOCS1_STAT1_DKD`) collapsed identically with `sd = 0.0000` to `mean_delta_global["WARS1"] = +0.0408`.
  - Report the non-fallback activation rate (`pct_non_fallback`) alongside every gene mean; exclude or flag genes with `>80%` exact fallback from downstream ranking or threshold gates.
- **Account for `ExpressionDecoder`'s list-length MLP features (`[is_up, rank, len(up), len(down)]`).**
  - Because `len(up)` and `len(down)` are explicit MLP inputs, changing `max_new_tokens` directly rescales decoded deltas even for identical prompts: `K562` `WARS1` shifted `1.70x–2.16x` from `512` tok (`99.58%` truncated) to `1,536` tok (`82.5%` truncated; cell-level `df = 4`: `PTPN2_EGFR_DKD` `p = 0.0002`, `PTPN2_SOCS1_DKD` `p = 0.121` NS).
- **Verify baseline target expression before interpreting perturbation prompts.**
  - `K562` expresses negligible/absent `EGFR`, yet `PTPN2_EGFR_DKD` produced the single highest `WARS1` delta (`+0.3992` at `1,536` tok), exposing text-prompt prior hallucination decoupled from the input expression vector.
- **Never use `tahoe` outputs for across-perturbation ranking or threshold-gated feedback loops without external recalibration.**
  - Across-perturbation ranking fails even on the fine-tuning corpus (`A549` pooled PB20 `n = 16`: `B2M r = -0.1280`, `rho = -0.0785`; top-5 positive extremes compressed `23.18x` raw / `16.07x` log-base-aligned on `B2M`; `Tofacitinib` sign-inverts positive across all 3 tested contexts; note that our `tahoe` small-molecule runs used PubChem Kekulé SMILES and require re-validation under RDKit canonical aromatic SMILES—see [`docs/inference_provenance.md`](inference_provenance.md) §5.1).
  - Threshold gates anchored to inert genes (`CD274 >= 0.05` fired in only `14 / 720 = 1.94%` of rollout turns) silently disable feedback pathways.

## 5. Evaluation, Units & Statistical Hygiene

- **Disclose train-set corpus overlap explicitly.**
  - `Tahoe-100M` is in `google/cellgemma-e4b`'s fine-tuning corpus; positive within-perturbation gene-panel correlations on `A549`, `COLO 205`, or `HT-29` must never be presented as out-of-distribution generalization.
- **Explicitly track log-base units (`log1p` vs. `log2FoldChange`).**
  - `ExpressionDecoder` outputs natural-log (`log1p`) deltas whereas `Tahoe-100M` DE tables use `log2FoldChange` (exact conversion factor `ln(2) = 0.693147`, or `1.442695x`). Always state both raw and log-base-aligned ratios when comparing amplitudes.
- **Audit control pseudoreplication before computing `p`-values.**
  - Resampled pseudobulks from `2–3` DMSO wells (`tahoe` pairwise `r = 0.7704–0.9253`) or `1` `PBMC3k` donor (`dong` pairwise `r = 0.8868–0.9168`) are not independent biological replicates. Always apply Benjamini-Hochberg FDR across multi-arm screens and report **both** exact raw `p`-values and BH-FDR `q`-values alongside `df` and truncation rates.
- **Keep composite metric definitions invariant and recompute from per-gene arrays.**
  - Legacy stored `immune_score` fields shifted from `0.25x GPNMB` (`R09–R10`) to `1.00x GPNMB` (`R11–R13`, up to `0.04553` discrepancy). Always recompute composite probes directly from raw per-gene outputs.
- **Avoid multi-turn autoregressive self-conditioning (`Source == Mean Global prediction`) and cross-decoder OOD prompting.**
  - Feeding model predictions back into single-turn prompt templates (`rollout_v1–v4`) or prompting the cytokine-trained `dong` decoder with small-molecule SMILES strings (`70.0%–93.3%` truncation, `0 / 9` arms surviving BH-FDR `q < 0.05`, `0 / 4` `v4` Turn-3 arms significant) produces unstable, truncation-dominated noise.
