# Inference & Prompt Provenance (`google/cellgemma-e4b`)

This document records the exact model revision, `ExpressionDecoder` architecture, GPU software stacks (`vLLM` and `torch`/`transformers`), verbatim prompt templates, and per-round decoding parameters used to generate all `7,561` raw GPU executions archived under [`data/raw/runs/`](../data/raw/runs/). Recording these verbatim enables external reviewers to separate genuine foundation-model behavior from prompt formatting, truncation checks, or inference-harness configuration.

---

## 1. Model Revision & `ExpressionDecoder` Architecture

- **Model ID:** `google/cellgemma-e4b` (Apache 2.0)
- **Exact HuggingFace `main` commit SHA:** `6212145e0131d3744171739ea5232afc6aaa7c76` (`2026-12-01T13:21:17Z`, sole release commit on `main`)
- **Base Architecture:** Gemma 4 E4B (dense, 8B total / 4.5B effective parameters with Per-Layer Embeddings, 42 layers, 512-token sliding window interleaved with global attention, 16K context length, 282K vocabulary including ~20K single-token human protein-coding gene symbols).
- **Pretrained `ExpressionDecoder` artifacts used from HuggingFace (`decoders/<name>/`):**
  - `decoders/tahoe/` (`config.json`, `model.safetensors`, `mean_delta_global.json`)
  - `decoders/k562/` (`config.json`, `model.safetensors`, `mean_delta_global.json`)
  - `decoders/dong/` (`config.json`, `model.safetensors`, `mean_delta_global.json`)
  - Auxiliary HuggingFace JSONs: `kg_sentences.json` (gene/cytokine descriptions), `controls_sample.json` (used for `K562` baseline control profiles).

### Exact `ExpressionDecoder` Forward Pass & Reconstruction Logic

Every runner reconstructs continuous natural-log (`log1p`) expression vectors from the Stage 1 `+GENE` / `-GENE` token list using the exact architecture and feature vector published in the `google/cellgemma-e4b` model card:

```python
class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features, control_expression):
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps
```

Stage 1 text tokens are parsed and decoded as:

```python
def reconstruct(text, genes, ctrl_expr, baseline, decoder):
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+") and t[1:].upper() in gene_to_idx]
    down = [t[1:].upper() for t in tokens if t.startswith("-") and t[1:].upper() in gene_to_idx]

    residual_vec = np.zeros_like(baseline)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats, ctrl_vals, idxs = [], [], []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                ctrl_vals.append(baseline[idx])
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(torch.tensor(feats, dtype=torch.float32),
                             torch.tensor(ctrl_vals, dtype=torch.float32))
        residual_vec[idxs] = deltas.cpu().numpy().flatten()  # last-occurrence overwrite on duplicates

    predicted_expr = baseline + residual_vec
    return predicted_expr, predicted_expr - ctrl_expr
```

This code directly explains three structural failure modes analyzed in [`DIAGNOSTICS_REPORT.md`](../DIAGNOSTICS_REPORT.md):
1. **Silent `mean_delta_global` fallback:** `baseline = np.maximum(0.0, ctrl_expr + mean_vec)`. Any gene omitted from `up` and `down` retains `residual_vec[idx] = 0.0`, so `predicted_lfc = baseline - ctrl_expr = mean_delta_global[gene]` identically (or `0.0` if clamped at zero).
2. **Length-feature confound:** `float(len(up))` and `float(len(down))` enter the MLP directly, causing predicted deltas to scale with `max_new_tokens` when outputs truncate (`K562` `512 -> 1,536` tok).
3. **Last-occurrence overwrite under duplicate tokens:** `residual_vec[idxs] = deltas` overwrites earlier ranks when duplicate gene tokens appear during runaway loops; Round 13's first-occurrence deduplication keeps only the first emitted token per gene symbol before calling `decoder(...)`.

---

## 2. Software Stacks & Hardware Configuration

### 2.1 `vLLM` Stack (`tahoe` `R01`–`R13`, `dong` Direct OOD, `rollout_v1`–`v4`)

- **Hardware:** `NVIDIA A100-SXM4-40GB` (and `NVIDIA A100 80GB PCIe` on `tahoe_r02_dose_lovo`), native `bfloat16`
- **Container / Dependencies (`python 3.11`):**
  ```bash
  pip install vllm huggingface_hub safetensors numpy
  ```
- **Model Initialization (`vllm.LLM`):**
  ```python
  llm = LLM(
      model="google/cellgemma-e4b",
      dtype="bfloat16",
      max_model_len=max_model_len,   # 8192 in R01-R10 & rollout_v1-v3; 12288 in R11-R13, dong direct, rollout_v4
      gpu_memory_utilization=0.90,
      enable_prefix_caching=True,    # False in R01; True in R02-R13, dong, rollout_v1-v4
  )
  ```
- **Sampling (`vllm.SamplingParams`):**
  ```python
  SamplingParams(
      temperature=temperature,           # 0.7 default; R13 swept 0.7, 0.3, 0.0
      max_tokens=max_new_tokens,         # 512 / 1024 / 2048 / 4096 / 8192 (see Section 4)
      seed=seed,
      stop=["<turn|>"],
      repetition_penalty=rep_penalty,    # omitted (=1.0) in R01-R12; R13 swept 1.00, 1.05, 1.10
  )
  ```
  - **Tokenization & sampling defaults note:** All `vLLM` runners passed raw prompt strings starting with literal `<bos><|turn>user\n...` directly to `llm.generate(prompts, sampling_params)` (not `TokensPrompt` with `add_special_tokens=False`), and omitted `top_k` / `top_p` (so `vLLM` defaulted to `top_k = -1, top_p = 1.0` rather than `google/cellgemma-e4b`'s `generation_config.json` defaults of `top_k = 64, top_p = 0.95`; see Section 5).
- **Truncation check evolution:**
  - `R01`–`R08` & `rollout_v1`–`v3`: `truncated = (gen_tokens >= max_new_tokens)` (did **not** inspect `finish_reason`, causing silent undercounting under `max_model_len = 8192`).
  - `R09`–`R13`, `dong` Direct OOD, & `rollout_v4`: `truncated = (comp.finish_reason == "length") or (gen_tokens >= max_new_tokens)`.

### 2.2 `torch` / `transformers` 4-Bit NF4 Stack (`k562` `R01`–`R07`)

- **Hardware:** Dual `NVIDIA T4` (16 GB VRAM each), pinned per device via `device_map={"": gpu_id}`
- **Dependencies:**
  ```bash
  pip install -U transformers accelerate bitsandbytes safetensors huggingface_hub
  ```
- **Model Initialization & Quantization:**
  ```python
  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_compute_dtype=torch.bfloat16,
      bnb_4bit_use_double_quant=True,
  )
  model = AutoModelForCausalLM.from_pretrained(
      "google/cellgemma-e4b",
      device_map={"": gpu_id},
      dtype=torch.bfloat16,
      quantization_config=bnb_config,
  ).eval()
  ```
- **Generation Call:**
  ```python
  eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  outputs = model.generate(
      **inputs,
      max_new_tokens=max_new_tokens,  # 512 in R01-R06; 1536 in R07
      do_sample=True,
      temperature=0.7,
      pad_token_id=tokenizer.pad_token_id,
      eos_token_id=[tokenizer.eos_token_id, eot_id],
  )
  ```

---

## 3. Verbatim Prompt Templates

All regimes share the exact Gemma 4 turn wrapper and `google/cellgemma-e4b` preamble (tokenized with `add_special_tokens=False` in the `transformers` `K562` runner; see §2.1 & §5.2 for raw-string `vLLM` tokenization):

```text
<bos><|turn>user
Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.

{perturbation_text}

Source: {top_1000_expressed_genes_descending}

Mean Global prediction: {top_1000_baseline_genes_descending}
Target: <turn|>
<|turn>model
```

Where `top_genes(vec, genes, k=1000)` formats `[genes[i] for i in np.argsort(vec)[::-1] if vec[i] > 0][:1000]` joined by spaces, and `baseline = np.maximum(0.0, ctrl_expr + mean_delta_global)`.

### 3.1 `tahoe` Single-Perturbation Prompts (`R01`–`R13`)

```text
Drug name: {compound_name}
Drug SMILES: {canonical_smiles}
Concentration: {concentration}
```

*(Example concentration values: `0.05 uM`, `0.1 uM`, `0.25 uM`, `0.5 uM`, `5.0 uM`; canonical SMILES resolved from PubChem.)*

### 3.2 `tahoe` Combinatorial `Drug + IFNG` Double-OOD Prompts (`R02`–`R13`)

Constructed via `_format_pert(drugs, cytokines, kg_sentences)` joining blocks with `\n\n`:

```text
Drug name: {compound_name}
Drug SMILES: {canonical_smiles}
Concentration: 0.5 uM

IFNG: {kg_sentences["IFNG"]}
```

For `IFNG_alone` arms, only the `IFNG: {kg_sentences["IFNG"]}` block is included. Multi-drug arms in `R02` join two `Drug name / Drug SMILES / Concentration` blocks with `\n\n`. *(Note: `kg_sentences["IFNG"]` already begins with `IFNG\n`, so `f"{gu}: {kg[gu]}"` produced a duplicated `IFNG: IFNG\n...` prefix; see Section 5.3.)*

### 3.3 `k562` Single / Double / Triple Knockdown Prompts (`R01`–`R07`)

Constructed from `kg_sentences.json` for `1`, `2`, or `3` target genes joined by `\n`:

```text
Gene knockdown: {kg_sentences[gene_1]}
Gene knockdown: {kg_sentences[gene_2]}
```

Baseline inputs were the `5` control cells (`cell_idx = 0..4`) provided in `google/cellgemma-e4b`'s bundled `controls_sample.json["k562"]`. In `K562` (DepMap/CCLE `ACH-000551`, chronic myelogenous leukemia), `EGFR` mRNA expression is negligible/absent (`~0` TPM in DepMap Expression Public / CCLE), establishing why peak `WARS1` shifts on `PTPN2_EGFR_DKD` reflect text-prompt prior hallucination rather than baseline target signaling.

### 3.4 `dong` Cross-Decoder Direct OOD Prompts (`dong_direct_ood_perturbations` & `R13 Part 2`)

Baseline inputs were `10` PB15 pseudobulks derived from `10x Genomics PBMC3k` `CD8+` T cells (`target_sum = 5000.0` calibrated to `dong` `bn0.running_mean[-1] = 0.4701`, `14,985` genes, `nnz = 3,901–4,350`). Prompts combine small-molecule SMILES blocks with cytokine `kg_sentences` blocks:

```text
Drug name: {compound_name}
Drug SMILES: {canonical_smiles}
Concentration: 0.25 uM

IFNG: {kg_sentences["IFNG"]}

TNF: {kg_sentences["TNF"]}
```

*(Baseline `Stim_IFNG+TNF` omits the drug block; unstimulated arms omit the `IFNG` and `TNF` blocks.)*

### 3.5 Multi-Turn Rollout Prompts (`rollout_v1`–`v4`)

Each trajectory runs `3` alternating tumor (`tahoe` decoder) and T-cell (`dong` decoder) turns:
- **Turn 1:** Standard baseline `prompt_base = np.maximum(0.0, cur_expr + mean_vec)`, state updated via `x_cur = np.maximum(0.0, ref_base + residual)`.
- **Turns 2–3 (Self-Conditioned Template Violation):** Sets `prompt_base = cur_expr`, injecting identical gene rankings into both `Source:` and `Mean Global prediction:` (`Source == Mean Global prediction`), and updates state with a damped residual `x_cur = np.maximum(0.0, cur_expr + 0.5 * residual)`.
- **Threshold Gates Between Turns:**
  - Tumor feedback gate (`Turn 2–3`): emits `IFNG` only when `last_tumor_immune_score >= 0.02`, **`last_tumor_cd274 < 0.05`**, and `eff_exh_ratio >= 3.0` (adding `TNF` if `eff_exh_ratio >= 5.0` or `GZMB > 0.30`).
  - When an `Untreated` arm has no drugs (`drugs == []`) and no triggered cytokines (`cyts == []`), generation is skipped (`gen_tokens = 0`, accounting for all `49` skipped slots).
  - T-cell gate: passes top-2 upregulated secreted ligands (`> 0.05` LFC), plus `IL2` and `IFNG` when `last_tumor_immune_score >= 0.08` and `last_tumor_cd274 < 0.05`.

---

## 4. Per-Round Decoding & Normalization Summary

| Run File | Decoder | Input Regime (`target_sum`) | Backend & `max_model_len` | `max_new_tokens` | `temp` / `rp` | Seeds | Truncation Check |
|---|---|---|---|---:|---|---|---|
| `tahoe_r01_a549_screen` | `tahoe` | PB20 (`1543.0`) | vLLM `8192` (`prefix=False`) | `512` (A), `1024` (B) | `0.7` / `1.0` | `42` (A); `101, 202, 303` (B) | `gen_tokens >= cap` |
| `tahoe_r02_dose_lovo` | `tahoe` | PB20 (`1543.0`) | vLLM `8192` | `2048` (`510`), `4096` (`150`) | `0.7` / `1.0` | `101, 202, 303` | `gen_tokens >= cap` |
| `tahoe_r03_factorial_a549_lovo` | `tahoe` | PB20 (`1543.0`) | vLLM `8192` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `gen_tokens >= cap` *(bug)* |
| `tahoe_r04_sc_colo205` | `tahoe` | SC (legacy sparse) | vLLM `8192` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `gen_tokens >= cap` *(partial bug)* |
| `tahoe_r05_lowdose` | `tahoe` | PB20 (A549) + SC (COLO205) | vLLM `8192` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `gen_tokens >= cap` *(partial bug)* |
| `tahoe_r06_sc_ht29` | `tahoe` | SC (legacy sparse) | vLLM `8192` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `gen_tokens >= cap` *(partial bug)* |
| `tahoe_r07_multi_moa` | `tahoe` | PB20 (A549) + SC (COLO205) | vLLM `8192` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `gen_tokens >= cap` *(partial bug)* |
| `tahoe_r08_sc_hs766t_loximvi` | `tahoe` | SC (legacy sparse) | vLLM `8192` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `gen_tokens >= cap` *(partial bug)* |
| `tahoe_r09_dynamic_range_extremes` | `tahoe` | PB20 (A549) + SC (COLO205) | vLLM `8192` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `finish_reason == "length"` |
| `tahoe_r10_pb20_revalidation` | `tahoe` | PB20 (`1543.0`) | vLLM `8192` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `finish_reason == "length"` |
| `tahoe_r11_pb20_expansion` | `tahoe` | PB20 (`1543.0`) | vLLM `12288` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `finish_reason == "length"` |
| `tahoe_r12_8192tok_audit` | `tahoe` | PB20 (`1543.0`) | vLLM `12288` | `8192` | `0.7` / `1.0` | `101, 202, 303` | `finish_reason == "length"` |
| `tahoe_r13_decoding_ablation` | `tahoe` + `dong` | PB20 (`1543.0`) + PB15 (`5000.0`) | vLLM `12288` | `4096` | `0.7/0.3/0.0` / `1.00/1.05/1.10` | `101, 202` (P1); `101` (P2) | `finish_reason == "length"` |
| `k562_r01`–`r06` | `k562` | HF `controls_sample.json` | Transformers NF4 (`T4 x 2`) | `512` | `0.7` / `1.0` | `42, 1337` | `generated_tokens >= 512` |
| `k562_r07` | `k562` | HF `controls_sample.json` | Transformers NF4 (`T4 x 2`) | `1536` | `0.7` / `1.0` | `42, 1337` | `generated_tokens >= 1536` |
| `dong_direct_ood_perturbations` | `dong` | PBMC3k PB15 (`5000.0`) | vLLM `12288` | `4096` | `0.7` / `1.0` | `101, 202, 303` | `finish_reason == "length"` |
| `rollout_v1` | `tahoe` + `dong` | PB20 + SC / PB15 | vLLM `8192` | `4096` (tu), `2048` (tc) | `0.7` / `1.0` | `101..106 + turn*1000/2000` | `gen_tokens >= cap` |
| `rollout_v2`–`v3` | `tahoe` + `dong` | PB20 + SC / PB15 | vLLM `8192` | `4096` | `0.7` / `1.0` | `seed + turn*1000/2000` | `gen_tokens >= cap` *(bug)* |
| `rollout_v4_pb20` | `tahoe` + `dong` | PB20 (`1543.0`) + PB15 (`5000.0`) | vLLM `12288` | `4096` | `0.7` / `1.0` | `seed + turn*1000/2000` | `finish_reason == "length"` |

---

## 5. Known Harness Deviations & Confounds

Cross-checking the raw runner scripts against the `google/cellgemma-e4b` model card, `generation_config.json`, HuggingFace Space `engine.py`, and HuggingFace Community Discussions (`#5`, `#8`, `#9`, `#23`, `#26`) identifies four harness deviations that affect how specific diagnostic findings should be interpreted:

1. **PubChem Uppercase Kekulé SMILES vs. RDKit Canonical Lowercase Aromatic SMILES (HF Discussions `#9`, `#5`):**
   - All `tahoe`, `dong`, and `rollout` small-molecule runs in `data/raw/runs/` passed PubChem uppercase Kekulé SMILES (e.g., `Panobinostat`: `CC1=C(C2=CC=CC=C2N1)CCNCC3=CC=C(C=C3)C=CC(=O)NO`) rather than RDKit canonical lowercase aromatic SMILES (`Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1`, used in the model card example and HF Space `engine.py`).
   - HF Discussion `#9` demonstrated that Kekulé SMILES strongly degrades Stage-1 `tahoe` predictions relative to RDKit aromatic SMILES, and HF Discussion `#5` showed `google/cellgemma-e4b` is strictly SMILES-grounded (no drug-name shortcut).
   - **Impact:** While `ExpressionDecoder`'s `mean_delta_global` fallback mechanism is architectural, the observed `tahoe` across-drug ranking collapse (`A549` PB20 `n = 16`, `COLO 205` SC `n = 11`) and `Tofacitinib` / `Encorafenib` sign inversions are **confounded by PubChem Kekulé SMILES** and require re-validation under RDKit canonical aromatic SMILES before attributing them solely to model weights.

2. **`vLLM` Sampling Defaults vs. `generation_config.json` & Raw-String `<bos>` Tokenization:**
   - `google/cellgemma-e4b`'s `generation_config.json` specifies `top_k = 64, top_p = 0.95`. Every `vLLM` runner passed `SamplingParams(temperature=0.7, ...)` without setting `top_k` or `top_p`, which defaults in `vLLM` to `top_k = -1, top_p = 1.0` (untruncated sampling across the 282K vocabulary).
   - Every `vLLM` runner also passed raw prompt strings beginning with literal `<bos><|turn>user\n...` directly to `llm.generate(prompts, sampling_params)` rather than pre-tokenized `TokensPrompt` with `add_special_tokens=False`; under `vLLM`'s default tokenization this can prepend a duplicate `<bos>` token. Both deviations may contribute to Stage-1 runaway generation rates in `vLLM` rounds.

3. **Duplicated Cytokine Prefix in `Drug + IFNG` and `dong` Prompts:**
   - `_format_pert()` formatted cytokine blocks as `f"{gu}: {kg[gu]}"` (e.g., `IFNG: {kg_sentences["IFNG"]}`), prepending `IFNG: ` to a `kg_sentences` string that already begins with `IFNG\n` (likewise for `TNF`, `IL2`, etc.).

4. **`R12` Prompt Scope & `K562` Quantization / Length-Feature Context (HF Space `engine.py`, Discussion `#26`):**
   - All `240` runs in `tahoe_r12_8192tok_audit.json` are out-of-distribution `IFNG_alone` or `Combo_*+IFNG` prompts on the `tahoe` decoder (zero single-drug `tahoe` prompts were included in `R12`).
   - All `280` `K562` runs (`R01`–`R07`) were executed under `4-bit NF4` quantization (`bitsandbytes`) at `max_new_tokens = 512` (`R01`–`R06`) and `1,536` (`R07`) rather than full `bfloat16` at `8,192` tokens. Note that HuggingFace Space `engine.py` explicitly clamps decoder length features with `max(len, 550)` (and HF Discussion `#26` discusses truncated list-length sensitivity), corroborating the architectural `[is_up, rank, len(up), len(down)]` confound documented in Section 5 of [`DIAGNOSTICS_REPORT.md`](../DIAGNOSTICS_REPORT.md).
