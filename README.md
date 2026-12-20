# Semantic Coherence & Transformer Architectures for Zero-Day Wordlist DGA Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow.svg)](https://huggingface.co/)
[![Benchmark 100% Executed](https://img.shields.io/badge/Benchmark-100%25%20Executed-success.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Research question:** Does an explicit word-level semantic coherence signal (FastText pairwise cosine similarity) let a compact classifier generalize to **zero-day wordlist-based Domain Generation Algorithms** under a fully blind Leave-Families-Out protocol — and where does it beat, or lose to, a fine-tuned 149.6M-parameter ModernBERT?

This repository contains the complete study: dataset construction, the leak-free evaluation protocol, seven benchmarked systems, all executed training notebooks, the frozen test-set artifacts (metrics, tables, 300-DPI figures), a verification script that recomputes every reported number from the committed metrics file, and a conference-formatted write-up of the study ([`paper/paper.tex`](paper/paper.tex); no PDF is committed, because the earlier build predated the rewrite of the `.tex` and no LaTeX toolchain was available to rebuild it).

---

## Table of Contents
1. [Overview & Contributions](#1-overview--contributions)
2. [The Evaluation Gap in Prior Work](#2-the-evaluation-gap-in-prior-work)
3. [Dataset & Leak-Free Leave-Families-Out Protocol](#3-dataset--leak-free-leave-families-out-protocol)
4. [Model Architectures & Training Specifications](#4-model-architectures--training-specifications)
5. [Master Benchmark Results](#5-master-benchmark-results)
6. [Analysis & Key Findings](#6-analysis--key-findings)
7. [Validation → Test Generalization Dynamics](#7-validation--test-generalization-dynamics)
8. [Publication Figures](#8-publication-figures)
9. [Limitations & Threats to Validity](#9-limitations--threats-to-validity)
10. [Repository Structure](#10-repository-structure)
11. [Reproducibility](#11-reproducibility)
12. [Citation](#12-citation)
13. [References](#13-references)

---

## 1. Overview & Contributions

Wordlist-based DGAs (Matsnu, Ngioweb, Pizd, Suppobox, Gozi, …) build domains by concatenating real dictionary words — `sugarmouse.com`, `travel-orange-river.info` — instead of emitting pseudo-random strings. At the character level these domains look like pronounceable compound words. In this corpus (`data/processed/train.csv`) wordlist-DGA SLDs are still somewhat longer (mean 15.6 characters vs 10.3 for benign) and have higher per-string Shannon entropy (3.20 vs 2.81 bits), but the distributions overlap heavily, and the entropy / n-gram baselines in §5 recover only 7–12% of the unseen wordlist families.

```text
Legitimate compound:   fishing-gear.com        -> semantically coherent words
Dictionary DGA:        sugar-claim-mouse.com   -> syntactically valid, semantically incoherent
```

The only signal that separates the two rows above is **word meaning** — invisible to character statistics, recoverable from frozen pretrained embeddings.

### What this work contributes

1. **A blind zero-day benchmark for wordlist DGAs.** A strict Leave-Families-Out (LFO) protocol over 43 DGA families + benign traffic (1.3M domains): model selection on 6 held-out validation families, and a single one-shot evaluation of the seven systems on 5 completely unseen test families — three of them wordlist, including `matsnu`, the family with the lowest recall for ModernBERT and Coherent (91% of its SLDs are hyphen-joined dictionary words).
2. **Two dual-branch architectures, compared against each other (single seed; the two differ in more than the coherence vector, see §4 and F2), plus a one-change ablation of the coherence branch (F8):**
   - **Dual-Branch v3** (4.39M parameters) — character BiLSTM + FastText word-sequence BiLSTM with learnable gated fusion (the larger comparison model), and
   - **Dual-Branch Coherent** (0.73M parameters) — a smaller variant of the same design (1-layer char encoder, different training recipe) plus an explicit **6-dimensional semantic coherence vector** (min/mean/max pairwise FastText cosine similarity of Viterbi-segmented words, token count, dictionary coverage, hyphen flag).
3. **Two soft-voting ensembles** (ModernBERT + each dual-branch variant) evaluated as candidate operating points (no threshold tuning or deployment evaluation was run; see F6).
4. **Empirical findings with a methodological point:** published wordlist-DGA numbers (e.g. Leyva La O et al.) are measured with other wordlist families in training, and this repo does not run the contrast that would quantify any inflation from that. At τ = 0.50 the 0.73M coherence model detects more `matsnu` domains than a fine-tuned 149.6M ModernBERT (17.60% vs 14.15%), but at about three times its false-positive rate; at matched rates ModernBERT is level or ahead, and it is also first on validation, so both apparent reversals are operating-point effects (F3, F7). A one-change ablation does not show that the coherence branch helps (F8). [Key findings →](docs/FINDINGS.md)

### Hypotheses

- **H1 — Semantic coherence.** Pairwise cosine distance between segmented word tokens in a frozen embedding space is an orthogonal detection signal for artificial dictionary concatenations that does not require memorizing any family's wordlist. (The one-change ablation, F8, shows no consistent benefit.)
- **H2 — Architectural efficiency.** A specialized 0.73M-parameter network with an explicit coherence feature can beat a 149.6M-parameter pretrained transformer on dictionary-compound families such as `matsnu`. **Not supported:** the lead exists only at τ = 0.50, where Coherent runs at about three times ModernBERT's false-positive rate; at matched rates ModernBERT is level (at 1%) or ahead (F3).

---

## 2. The Evaluation Gap in Prior Work

Two properties of the published literature motivate this benchmark's design:

**Wordlist leakage.** Recent comparative studies of wordlist-DGA detection (e.g., Leyva La O et al., 2025, under review — the strongest published baseline, 80.9% F1 with ModernBERT per the authors' model card) train on eight wordlist families that include `matsnu`, `suppobox`, and `manuelita`, then report generalization on the three families they held out (`bigviktor`, `ngioweb`, `pizd`). A model that has seen a family's dictionary does not learn "dictionary DGA" in general — it memorizes that malware's vocabulary. Botnet operators rotate dictionaries with one line of code; a detector that depends on having seen the list is defending against yesterday's malware.

**Subword fluency.** Subword tokenizers (BPE/WordPiece) split concatenated dictionary words into frequent, grammatical fragments. A plausible concern is that, to a transformer, a string like `sugarmouse` reads as fluent brand language. That is a hypothesis: no tokenizer or attention analysis was run here, and ModernBERT's `matsnu` recall (14.15%) is low but not zero (F3).

This work evaluates **everything under the harder condition**: no test family is ever seen in training or validation, and the checkpoint criterion itself is computed only on held-out validation families.

---

## 3. Dataset & Leak-Free Leave-Families-Out Protocol

**Corpus:** 1,303,795 domains merged from [UMUDGA](https://doi.org/10.17632/y8ph45msv8.1) (Zago et al., 2020), the wordlist-DGA benchmark released with Leyva La O et al. (2025, under review) (`Reynier/moe-wordlist-dga-models`), and benign domains from UMUDGA's `legit` list. Full provenance, licensing, and the merge/dedup pipeline: [`docs/DATASETS.md`](docs/DATASETS.md).

**Preprocessing:** all domains reduced to pure second-level domains via `tldextract` (e.g., `mail.google.co.uk → google`), lowercased, exact-FQDN deduplicated, non-ASCII dropped, empty / single-character / >100-character SLDs dropped (resulting SLD length range: 2–63; 99 rows removed in total). The character vocabulary (38 characters + 4 special tokens) is built **strictly from the training split**. An EDA suite in [`eda/`](eda) quantifies why this matters (TLD stripping drives dot frequency from 6.66% to exactly 0.0000%; digit, hyphen and vowel ratios barely move: 0.0416 → 0.0411, 0.0066 → 0.0064, 0.308 → 0.308).

### Partitioning (43 DGA families, zero family overlap across splits)

| Split | Total | DGA | Benign | Families | Purpose |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Train** | 1,259,799 | 629,947 | 629,852 | **32** (26 non-wordlist + 6 wordlist: `gozi`, `rovnix`, `nymaim`, `banjori`, `charbot`, `deception`), max 20k/family | Gradient updates only |
| **Val-Unseen** | 23,998 | 11,999 | 11,999 | **6 held-out** (wordlist: `suppobox`, `bigviktor`, `manuelita`; non-wordlist: `kraken`, `ranbyus`, `zeus-newgoz`) | Checkpoint selection on `val_wordlist_macro_recall` |
| **Test-Unseen** | 19,998 | 10,000 | 9,998 | **5 zero-day** (wordlist: `ngioweb`, `pizd`, `matsnu`; non-wordlist: `tinba`, `murofet`) | **Frozen, one-shot final benchmark** |

> [!IMPORTANT]
> **Leak-free guarantees:** (1) no full domain string appears in more than one split (cross-split exact-match check on the raw domain: 0 collisions). This holds at the full-domain level only: after TLD stripping, 1,311 val-unseen and 974 test-unseen second-level domains (SLDs) also occur in train, and 73 SLDs occur in both val-unseen and test-unseen (counted on `data/processed/*.csv`; 99% of the overlapping rows are benign); (2) the 5 test families were excluded from every training and model-selection decision, and the seven systems were evaluated on them **once**, after all their training was frozen (the ablation model of F8 was trained and scored later); (3) multi-variant families (e.g., `gozi_gpl/luther/nasa/rfc4343`) are version-grouped so no variant of a family can straddle splits. Design rationale for every split decision: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

---

## 4. Model Architectures & Training Specifications

Seven systems across three tiers were benchmarked. All deep models were trained on Kaggle (Tesla T4 16 GB); the classical baselines on a local RTX 3050 / CPU.

| Model | Type | Params | Input | Key hyperparameters | Checkpoint criterion |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Random Forest** | Classical ML | — | 11 handcrafted lexical features | 100 trees, Gini, class-weighted; fit on a 100k-row sample of train | single fit, no checkpoint selection |
| **XGBoost** | Gradient boosting | — | Same 11 features | `hist` (GPU), 400 trees, depth 8, lr 0.05 | single fit, no checkpoint selection |
| **Dual-Branch v3** | Deep (larger comparison model) | 4.39M | 2-layer char BiLSTM (hidden 320) + FastText word-seq BiLSTM (hidden 128), scalar gated fusion | AdamW lr 1e-4 (wd 5e-4), up to 20 epochs (early-stopped at 8), batch 64 × 2 accumulation, dropout 0.5, char-dropout 0.05, soft targets 0.05/0.95 | val wordlist macro-recall, with a 0.60 non-wordlist floor |
| **Dual-Branch Coherent** | Deep + explicit semantics (**proposed**) | **0.73M** | 1-layer char BiLSTM (hidden 128) + word BiLSTM (hidden 128) + **6D FastText pairwise-cosine coherence vector** (→ MLP 6→64→64) | BCE, soft targets 0.05/0.95, AdamW lr 3e-4 (wd 1e-4), 8 epochs, batch 128, dropout 0.4, char-dropout 0.05, scalar gated fusion | val wordlist macro-recall (no non-wordlist floor enforced; non-WL recall is only printed) |
| **ModernBERT-Base** | Pretrained transformer | 149.6M | BPE tokenized SLDs (max len 32) | Fine-tuned on the full 1.26M train set (configured: 4 epochs, ~39.4k steps), AdamW lr 3e-5, warmup 6%, FP16; scored at checkpoint-6000 (epoch 0.61) | val wordlist macro-recall |
| **Ensemble 1** | Soft voting | 154.0M | 0.5·p(BERT) + 0.5·p(v3) | τ = 0.50 | — |
| **Ensemble 2** | Soft voting | 150.3M | 0.5·p(BERT) + 0.5·p(Coherent) | τ = 0.50 | — |

### The 6D semantic coherence vector

For an SLD segmented by `wordninja` (Viterbi, Zipfian-frequency DP) into words $\{w_1,\dots,w_k\}$ with unit-normalized FastText vectors $e(w_i)$, compute all pairwise cosine similarities $S=\{s_{ij} = \cos(e(w_i), e(w_j))\}$:

1. $\min(S)$ — severe semantic divergence (expected to be low for unrelated words; not established: in the 8 hand-picked domains printed by the Coherent notebook, benign and DGA values overlap, see F2)
2. $\text{mean}(S)$ — average relatedness
3. $\max(S)$ — peak coherence
4. $\min(1,\ k/6)$ — normalized token count
5. $\min\!\big(1,\ \sum_i |w_i| / \max(L,1)\big)$ — dictionary coverage ratio
6. $\mathbb{I}(\texttt{-} \in \text{SLD})$ — explicit delimiter flag

Fusion is a learnable scalar gate $g=\sigma(W_g[h_{\text{char}}\|h_{\text{word}}])$ (one value per domain; in the Coherent model the gate input also includes the coherence encoding) applied as $h_{\text{fused}} = [\,g\,h_{\text{char}} \,\|\, (1-g)\,h_{\text{word}}\,]$ — a concatenation, not a sum. The Coherent model appends a 64-d MLP encoding of the 6D vector (not gated) before the classifier head.

<p align="center"><img src="reports/figures/model_architectures_comparison.png" width="760" alt="Dual-Branch v3 (4.39M) vs Dual-Branch Coherent (0.73M)"></p>

> **Design history worth reading:** the v3 lineage went through a documented debugging arc — the original gated-fusion implementation computed the gate but discarded it (fused = plain concat), fixed by scaling the branches before the head (`torch.cat([g*h_char, (1-g)*h_word])`); and a suspected model failure on `kraken` was attributed to a data artifact (its 2,000 val domains collapse to 499 unique SLDs, three dynamic-DNS hosts `mooo`/`dynserv`/`yi` accounting for 1,504 rows), not the model. Full notebook-by-notebook account: [`docs/NOTEBOOK_GUIDE.md`](docs/NOTEBOOK_GUIDE.md).

---

## 5. Master Benchmark Results

Frozen 19,998-domain test-unseen set (5 unseen families × 2,000 + 9,998 benign), single evaluation pass, τ = 0.50.

**Literature anchors** (context, not apples-to-apples — metrics and family mixes differ, see [Limitations](#9-limitations--threats-to-validity)):
- **Floor:** Drichel et al. (ARES 2022) — 19.444% median F1 for their best approach under a five-fold cross-validated leave-one-group-out evaluation over 94 DGArchive families.
- **Ceiling:** Leyva La O et al. (2025, under review) — 80.9% F1 (ModernBERT) / 84.6% (DomBertUrl), with **eight wordlist families in training**; the only genuinely held-out families in that study were `bigviktor`, `ngioweb`, `pizd`.

### Notebook → model → weights map

Wordlist macro-recall at τ = 0.50, as printed by the executed notebooks. **Val** = val-unseen (`suppobox`, `bigviktor`, `manuelita`), best saved checkpoint; **Test** = test-unseen overall wordlist macro (`ngioweb`, `pizd`, `matsnu`), one pass by [`scripts/run_final_master_evaluation.py`](scripts/run_final_master_evaluation.py) (the notebook [`06_final_test_evaluation`](training/06_final_test_evaluation.ipynb) only displays its saved outputs; it loads no model and no test CSV).

| Notebook | Model | Params | Val WL macro @0.5 | Test WL macro @0.5 | Weights file |
| :--- | :--- | ---: | :---: | :---: | :--- |
| [`01_rf_baseline`](training/01_rf_baseline.ipynb) | Random Forest, 11 lexical features (fit on a 100k-row sample) | — | 0.2177 | 0.117 | `training/weights/rf_best.pkl` |
| [`02_xgboost_baseline`](training/02_xgboost_baseline.ipynb) | XGBoost, 11 lexical features | — | 0.1617 | 0.069 | `training/weights/xgb_best.pkl` |
| [`03_dual_branch_v3`](training/03_dual_branch_v3.ipynb) | Dual-Branch v3 | 4,389,762 | 0.3892 | 0.256 | `training/weights/dual_branch_best.pt` |
| [`04_modernbert_finetune`](training/04_modernbert_finetune.ipynb) | ModernBERT-Base, scored at checkpoint-6000 (epoch 0.61) | 149.6M | 0.2605 | 0.350 | `training/weights/modernbertweights/training_weights/modernbert_best/` |
| [`05_dual_branch_coherent`](training/05_dual_branch_coherent.ipynb) | Dual-Branch Coherent | 729,026 | 0.3484 | 0.310 | `training/weights/dual_branch_coherent_best.pt` |
| [`experiments/06_ablation_v3_plus_coherence`](training/experiments/06_ablation_v3_plus_coherence.ipynb) | Ablation: v3 + coherence branch (scored in its own notebook) | 4,410,818 | 0.3516 | 0.289 | not committed |
| [`experiments/v2_gate_fix`](training/experiments/v2_gate_fix.ipynb) | Earlier experiment: dual-branch with the gate fix | 4,389,762 | 0.3214 | — | not kept |
| [`experiments/a1_mean_pool`](training/experiments/a1_mean_pool.ipynb) | Earlier experiment: dual-branch, mean-pooled word branch | 4,025,601 | 0.2727 | — | not kept |

Notes: weights are not committed. `dual_branch_best.pt` was re-scored on val-unseen and reproduces the v3 notebook's 0.3892 exactly (strict `load_state_dict` into the notebook's own class, 4,389,762 parameters). ModernBERT was configured for 4 epochs (39,368 steps) but the scored model is the step-6000 checkpoint, selected on val wordlist macro-recall; `modernbert_best/` is byte-identical to `checkpoint-6000`. ModernBERT's 149.6M is the sum of tensor shapes in `model.safetensors` (149,606,402 parameters, 138 F32 tensors), the single figure used throughout this repo; derived sizes are Ensemble 1 = 154.0M (+ v3) and Ensemble 2 = 150.3M (+ Coherent). The two experiments were validation-only runs and were never scored on test-unseen.

### Master table

| Model | Zero-Shot WL (`ngioweb`+`pizd`) | `matsnu` (hard) | Overall WL Macro | Non-WL Macro | Benign Specificity | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 12.88% | 9.25% | 11.67% | 93.45% | 82.68% | 0.5489 | 0.6771 | 0.7335 |
| **XGBoost** | 9.93% | 0.95% | 6.93% | 94.03% | 86.18% | 0.5369 | 0.6577 | 0.7315 |
| **Dual-Branch v3** | 30.50% | 15.70% | 25.57% | 99.93% | 85.55% | 0.6516 | 0.7440 | 0.8059 |
| **Dual-Branch Coherent** | 37.75% | **17.60%** 🏆 | 31.03% | 99.95% | 86.23% | 0.6799 | 0.7671 | 0.8239 |
| **ModernBERT-Base** | **45.45%** | 14.15% | **35.02%** | 99.90% | **95.56%** 🏆 | **0.7372** | **0.8330** | **0.8787** |
| **Ensemble 1 (BERT + v3)** | 42.93% | 12.80% | 32.88% | 99.98% | 94.84% | 0.7244 | 0.7977 | 0.8550 |
| **Ensemble 2 (BERT + Coh)** | 44.35% | 14.05% | 34.25% | **100.00%** | 94.88% | 0.7310 | 0.8085 | 0.8624 |

### Per-family recall / benign specificity (2,000 domains per family)

| Model | `ngioweb` (WL) | `pizd` (WL) | `matsnu` (hard WL) | `tinba` (NWL) | `murofet` (NWL) | `legit` (benign) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 9.10% | 16.65% | 9.25% | 93.85% | 93.05% | 82.68% |
| **XGBoost** | 6.30% | 13.55% | 0.95% | 94.85% | 93.20% | 86.18% |
| **Dual-Branch v3** | 49.85% | 11.15% | 15.70% | 99.90% | 99.95% | 85.55% |
| **Dual-Branch Coherent** | 57.10% | 18.40% | **17.60%** 🏆 | 99.90% | **100.00%** | 86.23% |
| **ModernBERT-Base** | **68.25%** | **22.65%** | 14.15% | 99.85% | 99.95% | **95.56%** 🏆 |
| **Ensemble 1 (BERT + v3)** | 66.40% | 19.45% | 12.80% | **100.00%** | 99.95% | 94.84% |
| **Ensemble 2 (BERT + Coh)** | 68.30% | 20.40% | 14.05% | **100.00%** | **100.00%** | 94.88% |

### 95% bootstrap intervals (test split, τ = 0.50)

Percentile bootstrap, stratified by family, 10,000 resamples ([`scripts/bootstrap_ci.py`](scripts/bootstrap_ci.py), output in [`reports/metrics/bootstrap_ci.json`](reports/metrics/bootstrap_ci.json)). All values are percentages. **They describe test-set sampling noise only**: each model is one training run, so they say nothing about how much a re-trained model would differ. ROC-AUC, PR-AUC and matched-rate results, which need per-domain scores, follow below.

| System | `ngioweb` | `pizd` | `matsnu` | `tinba` | `murofet` | Zero-shot WL | WL macro | Non-WL macro | Benign FPR | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 7.8–10.3 | 15.0–18.3 | 8.0–10.5 | 92.8–94.8 | 91.9–94.2 | 11.9–13.9 | 10.9–12.5 | 92.7–94.2 | 16.6–18.1 | 54.3–55.5 |
| XGBoost | 5.2–7.4 | 12.0–15.1 | 0.5–1.4 | 93.8–95.8 | 92.1–94.3 | 9.0–10.9 | 6.3–7.6 | 93.3–94.8 | 13.2–14.5 | 53.2–54.2 |
| Dual-Branch v3 | 47.6–52.0 | 9.8–12.6 | 14.1–17.3 | 99.8–100.0 | 99.9–100.0 | 29.2–31.8 | 24.5–26.6 | 99.8–100.0 | 13.8–15.2 | 64.6–65.7 |
| v3 + coherence (ablation) | 55.2–59.6 | 13.5–16.7 | 12.7–15.8 | 99.8–100.0 | 100.0–100.0 | 34.9–37.6 | 27.9–29.9 | 99.9–100.0 | 12.1–13.4 | 66.9–67.9 |
| Dual-Branch Coherent | 55.0–59.2 | 16.7–20.1 | 16.0–19.4 | 99.8–100.0 | 100.0–100.0 | 36.4–39.1 | 30.0–32.1 | 99.9–100.0 | 13.1–14.5 | 67.4–68.6 |
| ModernBERT-Base | 66.2–70.3 | 20.8–24.5 | 12.7–15.7 | 99.7–100.0 | 99.9–100.0 | 44.1–46.8 | 34.0–36.1 | 99.8–100.0 | 4.0–4.9 | 73.2–74.2 |
| Ensemble 1 (BERT + v3) | 64.3–68.4 | 17.8–21.1 | 11.3–14.3 | 100.0–100.0 | 99.9–100.0 | 41.6–44.2 | 31.9–33.9 | 99.9–100.0 | 4.7–5.6 | 71.9–73.0 |
| Ensemble 2 (BERT + Coh) | 66.2–70.3 | 18.6–22.1 | 12.5–15.6 | 100.0–100.0 | 100.0–100.0 | 43.0–45.7 | 33.2–35.2 | 100.0–100.0 | 4.7–5.6 | 72.6–73.6 |

### ROC-AUC and PR-AUC with 95% intervals

Per-domain scores were regenerated from the saved weights by [`scripts/rescore_and_intervals.py`](scripts/rescore_and_intervals.py) (output in [`reports/metrics/score_intervals.json`](reports/metrics/score_intervals.json)). The script reproduces the committed per-family recall, ROC-AUC and PR-AUC of all seven systems before computing anything. v3's validation wordlist macro-recall (38.92%) reproduces on CPU; on the evaluation GPU three validation domains within 0.0002 of the threshold fall on the other side, one of which is a wordlist domain (38.94%).

| System | Test ROC-AUC | Test PR-AUC | Val ROC-AUC |
| :--- | :---: | :---: | :---: |
| Random Forest | 0.6771 (0.671–0.683) | 0.7335 (0.729–0.738) | 0.6809 (0.675–0.687) |
| XGBoost | 0.6577 (0.652–0.663) | 0.7315 (0.728–0.735) | 0.6999 (0.694–0.706) |
| Dual-Branch v3 | 0.7440 (0.739–0.749) | 0.8059 (0.802–0.810) | 0.7868 (0.782–0.792) |
| v3 + coherence (ablation) | 0.7668 (0.762–0.772) | 0.8217 (0.818–0.825) | 0.7793 (0.774–0.784) |
| Dual-Branch Coherent | 0.7671 (0.762–0.772) | 0.8239 (0.820–0.828) | 0.7631 (0.758–0.768) |
| ModernBERT-Base | 0.8330 (0.829–0.838) | 0.8787 (0.876–0.882) | 0.7683 (0.763–0.773) |
| Ensemble 1 (BERT + v3) | 0.7977 (0.793–0.802) | 0.8550 (0.852–0.858) | 0.7996 (0.795–0.805) |
| Ensemble 2 (BERT + Coh) | 0.8085 (0.804–0.813) | 0.8624 (0.859–0.866) | 0.7809 (0.776–0.786) |

### Test recall at matched benign false-positive rate

Each threshold is the quantile of that system's benign test scores that gives the rate; intervals choose it again in every resample. **These rows change the reading of the τ = 0.50 tables:** ModernBERT is ahead of Coherent on all three test wordlist families at every rate from 4.44% up, and level with it on `matsnu` at 1%.

| False-positive rate | System | `ngioweb` | `pizd` | `matsnu` | WL macro |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1% | ModernBERT-Base | 34.10% (29.3–39.3) | 13.45% (11.6–15.3) | 4.00% (2.9–5.2) | 17.18% (15.1–19.6) |
| 1% | Dual-Branch Coherent | 3.65% (2.1–5.0) | 1.10% (0.6–1.6) | 4.40% (3.4–5.5) | 3.05% (2.3–3.8) |
| 1% | Dual-Branch v3 | 4.00% (2.9–5.5) | 0.15% (0.0–0.4) | 3.35% (2.5–4.3) | 2.50% (2.0–3.2) |
| 1% | v3 + coherence (ablation) | 4.35% (2.8–5.7) | 1.05% (0.5–1.7) | 3.25% (2.4–4.2) | 2.88% (2.1–3.6) |
| 4.44% | ModernBERT-Base | 68.30% (64.5–71.1) | 22.70% (20.5–24.7) | 14.25% (12.0–16.1) | 35.08% (32.9–36.7) |
| 4.44% | Dual-Branch Coherent | 29.60% (26.3–32.8) | 5.70% (4.3–7.0) | 10.35% (9.0–11.8) | 15.22% (13.6–16.7) |
| 4.44% | Dual-Branch v3 | 19.75% (17.6–21.9) | 2.35% (1.7–3.1) | 8.95% (7.7–10.3) | 10.35% (9.4–11.4) |
| 4.44% | v3 + coherence (ablation) | 28.10% (25.1–31.1) | 5.75% (4.5–7.0) | 9.15% (7.8–10.5) | 14.33% (12.9–15.8) |
| 13.77% | ModernBERT-Base | 90.05% (88.6–91.5) | 35.40% (33.2–37.7) | 29.15% (27.0–31.2) | 51.53% (50.3–52.8) |
| 13.77% | Dual-Branch Coherent | 57.10% (54.7–59.5) | 18.45% (16.6–20.4) | 17.60% (16.0–19.4) | 31.05% (29.8–32.4) |
| 13.77% | Dual-Branch v3 | 48.20% (45.2–51.0) | 10.30% (8.7–12.0) | 15.30% (13.7–17.0) | 24.60% (23.1–26.1) |
| 13.77% | v3 + coherence (ablation) | 59.40% (56.8–61.9) | 16.15% (14.2–17.8) | 14.70% (13.1–16.3) | 30.08% (28.7–31.3) |
| 14.45% | ModernBERT-Base | 90.50% (89.1–92.0) | 36.35% (34.0–38.6) | 29.70% (27.7–32.2) | 52.18% (50.9–53.6) |
| 14.45% | Dual-Branch Coherent | 58.10% (55.6–60.5) | 19.30% (17.4–21.3) | 17.85% (16.2–19.7) | 31.75% (30.5–33.2) |
| 14.45% | Dual-Branch v3 | 49.85% (47.1–52.5) | 11.15% (9.7–13.1) | 15.70% (14.1–17.3) | 25.57% (24.2–27.0) |
| 14.45% | v3 + coherence (ablation) | 60.55% (58.1–63.7) | 16.45% (14.8–18.3) | 14.95% (13.4–16.6) | 30.65% (29.5–32.2) |

### Wordlist macro-recall at matched rates, validation and test

The last column uses v3's rate at τ = 0.50 on that split (15.03% validation, 14.45% test).

| Split | System | 1% | 5% | 10% | v3's rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Validation | ModernBERT-Base | 12.52% (11.1–13.7) | 27.15% (25.8–28.7) | 38.37% (36.8–39.9) | 45.67% (44.2–47.3) |
| Validation | Dual-Branch Coherent | 6.33% (5.4–7.5) | 20.37% (18.9–21.8) | 29.27% (28.0–30.8) | 36.17% (34.7–37.6) |
| Validation | Dual-Branch v3 | 5.23% (4.4–6.4) | 21.22% (19.8–22.6) | 31.39% (29.9–32.8) | 38.94% (37.6–40.5) |
| Validation | v3 + coherence (ablation) | 7.63% (6.3–8.7) | 22.25% (20.9–23.5) | 30.80% (29.5–32.2) | 36.79% (35.5–38.2) |
| Test | ModernBERT-Base | 17.18% (15.1–19.6) | 36.47% (35.0–38.1) | 46.97% (45.6–48.3) | 52.18% (50.9–53.6) |
| Test | Dual-Branch Coherent | 3.05% (2.3–3.8) | 16.58% (15.3–17.8) | 25.35% (23.9–26.9) | 31.75% (30.5–33.2) |
| Test | Dual-Branch v3 | 2.50% (2.0–3.2) | 11.35% (10.2–12.6) | 19.40% (18.1–20.6) | 25.57% (24.2–27.0) |
| Test | v3 + coherence (ablation) | 2.88% (2.1–3.6) | 15.63% (14.3–17.0) | 25.02% (23.6–26.4) | 30.65% (29.5–32.2) |

### Full diagnostics (τ = 0.50)

| Model | Accuracy | Precision | Recall | Specificity | FPR | F1 (binary) | MCC | TP | FP | TN | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 63.53% | 71.93% | 44.38% | 82.68% | 17.32% | 0.5489 | 0.2929 | 4,438 | 1,732 | 8,266 | 5,562 |
| **XGBoost** | 63.97% | 75.14% | 41.77% | 86.18% | 13.82% | 0.5369 | 0.3119 | 4,177 | 1,382 | 8,616 | 5,823 |
| **Dual-Branch v3** | 70.43% | 79.29% | 55.31% | 85.55% | 14.45% | 0.6516 | 0.4286 | 5,531 | 1,445 | 8,553 | 4,469 |
| **Dual-Branch Coherent** | 72.41% | 80.97% | 58.60% | 86.23% | 13.77% | 0.6799 | 0.4664 | 5,860 | 1,377 | 8,621 | 4,140 |
| **ModernBERT-Base** | **78.26%** | **93.21%** | **60.97%** | **95.56%** | **4.44%** | **0.7372** | **0.6025** | 6,097 | 444 | 9,554 | 3,903 |
| **Ensemble 1 (BERT + v3)** | 77.28% | 92.05% | 59.72% | 94.84% | 5.16% | 0.7244 | 0.5827 | 5,972 | 516 | 9,482 | 4,028 |
| **Ensemble 2 (BERT + Coh)** | 77.71% | 92.20% | 60.55% | 94.88% | 5.12% | 0.7310 | 0.5901 | 6,055 | 512 | 9,486 | 3,945 |

Machine-readable copies: [`reports/metrics/complete_evaluation_metrics.json`](reports/metrics/complete_evaluation_metrics.json), [`reports/tables/`](reports/tables) (CSV + LaTeX), paper-ready snippets included.

---

## 6. Analysis & Key Findings

**F1 — Classical lexical features recover little of the unseen wordlist families.** Random Forest (fit on a 100k-row sample) reaches 11.67% and XGBoost 6.93% wordlist macro-recall; on `matsnu` XGBoost detects 19 of 2,000 domains (0.95%). Handcrafted statistics (entropy, vowel/consonant ratios, common-bigram/trigram ratios, length) do much better on the unseen non-wordlist families (93–94%).

**F2 — The Coherent model beats v3, but this is not a controlled ablation.** The 0.73M Coherent model reaches 31.03% wordlist macro-recall vs 25.57% for the 4.39M v3 (**+5.46 points absolute, +21.4% relative**) and `matsnu` recall 17.60% vs 15.70%. The two models differ in more than the coherence vector: v3 has a 2-layer, 320-unit char BiLSTM, dropout 0.5, lr 1e-4, batch 64 × 2 and a 0.60 non-wordlist floor (early-stopped at epoch 8); Coherent has a 1-layer, 128-unit char BiLSTM, dropout 0.4, lr 3e-4, batch 128, 8 epochs and no floor. Both best checkpoints are epoch 1, and there is one seed per model. The gain therefore cannot be attributed to the coherence vector alone; the smaller size only shows it is not explained by extra capacity. At matched false-positive rates Coherent stays ahead of v3 on test from 4.44% up; on validation v3 is ahead at 10–15%, the two are level at 4.44–5%, and Coherent is ahead at 1%. F8 reports the version that changes only the coherence branch.

**F3 — The `matsnu` lead of the 0.73M model is an operating-point effect.** At τ = 0.50 Dual-Branch Coherent detects 352/2,000 `matsnu` domains (17.60%) and ModernBERT 283/2,000 (14.15%), at false-positive rates of 13.77% and 4.44%. Held to the same rate, ModernBERT is ahead from 4.44% up (at 4.44%: 14.25% vs 10.35%, paired difference 3.90 points, 95% interval 1.60–5.70; at 13.77%: 29.15% vs 17.60%, 11.55, 9.50–13.45) and level at 1% (4.00% vs 4.40%). The one-change ablation (F8) did not raise `matsnu` recall either. On `ngioweb` and `pizd` ModernBERT is ahead at τ = 0.50 and further ahead at matched rates.

**F4 — ModernBERT wins overall, and that is part of the result.** Best F1 (0.7372 vs 0.6799), ROC-AUC (0.8330), and benign specificity (95.56% — 444 false positives vs 1,377), A likely reason is that web-scale pretraining gives it a better model of legitimate naming, but no error analysis of the false positives was run, so this is a hypothesis. The honest summary: **the transformer dominates aggregate and specificity metrics; Coherent's higher `matsnu` recall at τ = 0.50 comes at about three times its false-positive rate and reverses at matched rates.**

**F5 — Efficiency per parameter.**

| Model | Params | WL Macro Recall | Recall / M-Param |
| :--- | :---: | :---: | :---: |
| Dual-Branch Coherent | 0.73M | 31.03% | 42.51 |
| Dual-Branch v3 | 4.39M | 25.57% | 5.82 |
| ModernBERT-Base | 149.6M | 35.02% | 0.23 |

Coherent delivers ~180× ModernBERT's wordlist recall per million parameters, trading 3.99 points of macro-recall and a higher false-positive rate for it. Parameter counts exclude the frozen FastText `cc.en.300.bin` (7.24 GB) that both dual-branch models load at inference, so this is a per-parameter comparison, not a deployment-size or CPU-feasibility claim; no latency or memory benchmark was run. The ratio also depends on the operating point: at ModernBERT's 4.44% false-positive rate Coherent's wordlist macro-recall is 15.22% against ModernBERT's 35.08%, which roughly halves it.

**F6 — Soft-voting with ModernBERT did not improve on ModernBERT alone.** Ensemble 2 (BERT + Coherent): 100.00% recall on unseen non-wordlist families (ModernBERT 99.90%), but 34.25% wordlist macro-recall (35.02%), 94.88% benign specificity (95.56%; 512 vs 444 false alarms), F1 0.7310 (0.7372) and ROC-AUC 0.8085 (0.8330). Ensemble 1 (BERT + v3) is likewise below ModernBERT on wordlist macro-recall (32.88%), specificity (94.84%), F1 (0.7244) and AUC (0.7977). No threshold tuning or deployment evaluation was run, so neither ensemble is established as a deployable operating point.

**F7 — At τ = 0.50 validation wordlist recall did not predict test wordlist recall; at matched rates ModernBERT is first on both.** Moving from the validation families to the unseen test families, every model except ModernBERT loses wordlist macro-recall: Random Forest 21.77% → 11.67% (↓10.10), XGBoost 16.17% → 6.93% (↓9.24), Dual-Branch v3 38.92% → 25.57% (↓13.35) and Dual-Branch Coherent 34.84% → 31.03% (↓3.81). Only ModernBERT rises, 26.05% → 35.02% (↑8.97). The validation ordering (v3 > Coherent > ModernBERT) is the reverse of the test ordering (ModernBERT > Coherent > v3). Caveats: one seed per model, three validation wordlist families of 2,000 domains each, and all three deep models' selected checkpoints come from within the first epoch (v3 and Coherent: epoch 1, after which validation wordlist recall fell; ModernBERT: step 6,000, epoch 0.61), so the validation ordering is weak evidence about test behaviour and these numbers do not show that selecting on `val_wordlist_macro_recall` picks structure that transfers. Much of the reversal is operating point (ModernBERT runs at a 4.58% validation false-positive rate against v3's 15.03%): at v3's rate, wordlist macro-recall is ModernBERT 45.67%, v3 38.94%, Coherent 36.17% on validation and ModernBERT 52.18%, Coherent 31.75%, v3 25.57% on test. v3 and Coherent still change places. Full numbers: [`docs/FINDINGS.md`](docs/FINDINGS.md).

**F8 — A one-change ablation does not show that the coherence branch helps.** v3 was trained again with only Coherent's coherence branch added (4,410,818 parameters, seed value 42, one run; [`training/experiments/06_ablation_v3_plus_coherence.ipynb`](training/experiments/06_ablation_v3_plus_coherence.ipynb)). 95% bootstrap intervals in parentheses:

| | v3 | v3 + coherence |
| :--- | :---: | :---: |
| Val WL macro | 38.92% (37.7–40.1) | 35.16% (33.9–36.3) |
| Test WL macro | 25.57% (24.5–26.6) | 28.90% (27.9–29.9) |
| `ngioweb` | 49.85% (47.6–52.0) | 57.45% (55.2–59.6) |
| `pizd` | 11.15% (9.8–12.6) | 15.05% (13.5–16.7) |
| `matsnu` | 15.70% (14.1–17.3) | 14.20% (12.7–15.8) |
| Test benign FPR | 14.45% (13.8–15.2) | 12.77% (12.1–13.4) |
| Test ROC-AUC | 0.7440 (0.739–0.749) | 0.7668 (0.762–0.772) |
| Test PR-AUC | 0.8059 (0.802–0.810) | 0.8217 (0.818–0.825) |
| Val ROC-AUC | 0.7868 (0.782–0.792) | 0.7793 (0.774–0.784) |

At τ = 0.50 test wordlist macro-recall rose by 3.33 points and validation wordlist macro-recall fell by 3.77, each with non-overlapping intervals. At matched rates the test gain holds from 4.44% up (3.98–6.02 points, all from `ngioweb` and `pizd`), while on validation the ablation model is 2.15 points behind v3 at v3's rate, level at 5–10% and 2.40 ahead at 1%; validation ROC-AUC is 0.0075 lower. The effect therefore depends on the set of unseen families and on the operating point. Validation wordlist macro-recall also ranged from 0.23 to 0.39 across the epochs of the single v3 run. `matsnu` did not rise: at v3's false-positive rate the ablation model detects 14.95% (v3 15.70%). Caveats: one run per arm, different random streams despite the same seed value, a later software stack, and the run was made after the test results were known.

---

## 7. Validation → Test Generalization Dynamics

| Model | Val Acc | Test Acc | Val F1 | Test F1 | Val WL Macro | Test WL Macro | Val ROC-AUC | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 66.58% | 63.53% (↓3.05) | 0.5961 | 0.5489 (↓0.047) | 21.77% | 11.67% (↓10.10) | 0.6809 | 0.6771 |
| XGBoost | 66.84% | 63.97% (↓2.87) | 0.5839 | 0.5369 (↓0.047) | 16.17% | 6.93% (↓9.24) | 0.6999 | 0.6577 |
| Dual-Branch v3 | 72.95% | 70.43% (↓2.52) | 0.6925 | 0.6516 (↓0.041) | 38.92% | 25.57% (↓13.35) | 0.7867 | 0.7440 |
| Dual-Branch Coherent | 72.46% | 72.41% (↓0.05) | 0.6815 | 0.6799 (↓0.002) | 34.84% | 31.03% (↓3.81) | 0.7631 | 0.7671 |
| ModernBERT-Base | 72.84% | 78.26% (↑5.42) | 0.6493 | 0.7372 (↑0.088) | 26.05% | 35.02% (↑8.97) | 0.7683 | 0.8330 |

---

## 8. Publication Figures

All figures at 300 DPI in [`reports/figures/`](reports/figures), generated by [`scripts/run_final_master_evaluation.py`](scripts/run_final_master_evaluation.py) (figures 1–4, 6 and 7; [`training/06_final_test_evaluation.ipynb`](training/06_final_test_evaluation.ipynb) only displays them) and [`scripts/generate_model_diagrams.py`](scripts/generate_model_diagrams.py) (the architecture figure):

1. `fig1_roc_curves.png` — ROC curves, all 7 systems
2. `fig2_pr_curves.png` — precision–recall curves with average precision
3. `fig3_confusion_matrices_grid.png` — 7-panel confusion grid with exact counts
4. `fig4_per_family_recall_barchart.png` — per-family recall for all 7 systems on the test split (last group: benign specificity)
5. `fig6_threshold_tradeoff_curves.png` — wordlist recall vs benign specificity across τ ∈ [0.05, 0.95] (30 thresholds)
6. `fig7_error_breakdown_donuts.png` — FP vs FN composition for four systems (Random Forest, ModernBERT, v3, Ensemble 1)
7. `model_architectures_comparison.png` — the two proposed architectures, side by side

All figures show the default threshold τ = 0.50 and none of them shows the matched-false-positive-rate comparison (see the tables above and [`docs/FINDINGS.md`](docs/FINDINGS.md), F3). Figures 5 (recall bars beside published F1 values from other protocols) and 8 (a radar with a hand-entered efficiency axis) were removed; the remaining files keep their original numbers.

---

## 9. Limitations & Threats to Validity

Stated plainly, so the results can be judged accurately:

1. **Only 3 held-out wordlist test families.** Stronger than a single-family design, but per-family numbers are case studies, not a statistically robust average.
2. **`manuelita` is a validation-time diagnostic, not a blind test case.** A deliberate derisking choice: it is a known-hard family, and keeping it in validation preserves an actionable read during training at the cost of a clean one-shot score.
3. **Anchor comparisons are contextual, not exact.** Drichel et al.'s 19.4% is a median leave-one-group-out F1 over 94 DGArchive families; Leyva La O et al.'s 80.9% is F1 with eight wordlist families in training and measured on their held-out trio. Our recall numbers use a different metric and family mix. The defensible comparisons are internal (same protocol, same data) and on `ngioweb`+`pizd`, the only families the ceiling study genuinely held out.
4. **`matsnu` is one family.** Results on it are a case study of one hyphen-joined dictionary family.
5. **Deterministic data.** UMUDGA domains come from running each family's DGA in a controlled environment with fixed parameters (per the UMUDGA data descriptor) — realistic strings, but not live sinkhole traffic; registration-time and reputation signals are absent.
6. **Benign set is "easy mode."** The benign set is UMUDGA's `legit` list of top domains, structurally far from adversarial negatives; production FPR will be worse than measured here.
7. **Segmentation & embedding coverage.** `wordninja` uses unigram frequencies — boundary errors on rare or multilingual concatenations degrade the coherence vector; FastText embeddings are English-centric (IDNs and non-English wordlist DGAs need multilingual spaces).
8. **Threshold calibration.** All reported numbers use τ = 0.50; SOC deployment requires tuning against a cost-sensitive false-positive budget (see `fig6` for the full trade-off curve).
9. **Family grouping is a judgement call.** The wordlist / non-wordlist labels are this repo's own grouping (see `docs/DATASETS.md`); `banjori` is counted as wordlist and kept in training, and some sources do list it as dictionary-based, but its wordlist status was not independently verified here. `charbot` is an adversarially generated family included for robustness.
10. **One run per model.** Every number is a single seed (`SEED=42`). The bootstrap intervals in §5 cover test-set sampling only, not training-run variation; both dual-branch checkpoints are epoch 1 and ModernBERT's is step 6,000, so validation-based selection is weak (F7).
11. **SLD overlap across splits.** Splits are disjoint on families and on full domain strings, but 1,311 val and 974 test SLDs also occur in train and 73 SLDs occur in both val and test (§3); this was not removed and its effect on the results was not measured.

---

## 10. Repository Structure

```text
dga-detection-generalization/
├── README.md                        # This document
├── LICENSE                          # MIT
├── CITATION.cff                     # Citation metadata
├── requirements.txt                 # Dependencies (+ execution-environment notes)
├── build_dataset.py                 # Dataset merge + LFO split pipeline (DGA_DATA_ROOT env var)
├── evaluate_data_readiness.py       # Split/leakage/vocab audit
├── DATA_READINESS_EVALUATION.md     # Pre-training data audit (split volumes, leakage checks)
│
├── docs/
│   ├── FINDINGS.md                  # Every finding: claim -> numbers -> evidence
│   ├── METHODOLOGY.md               # Protocol design rationale, checkpoint criterion
│   ├── DATASETS.md                  # Provenance, licensing, merge rules
│   ├── NOTEBOOK_GUIDE.md            # Executed-run map, environments, artifacts, debug log
│   └── LITERATURE_REVIEW.md         # Survey of wordlist-DGA detection literature
│
├── eda/                             # Exploratory analysis suite (5 notebooks + figures)
├── training/                        # Training & evaluation notebooks (executed) + baseline QA figures
│   ├── 01_rf_baseline.ipynb         #   Random Forest (executed, local)
│   ├── 02_xgboost_baseline.ipynb    #   XGBoost (executed, local GPU)
│   ├── 03_dual_branch_v3.ipynb      #   Dual-Branch v3 (executed, Kaggle T4)
│   ├── 04_modernbert_finetune.ipynb #   ModernBERT fine-tune (executed, Kaggle T4)
│   ├── 05_dual_branch_coherent.ipynb #  Dual-Branch Coherent (executed, Kaggle T4)
│   ├── 06_final_test_evaluation.ipynb # Displays the frozen test benchmark outputs (executed locally)
│   ├── experiments/                 #   06_ablation_v3_plus_coherence; earlier val-only runs v2_gate_fix, a1_mean_pool
│   ├── figures/                     #   Baseline QA plots (RF/XGBoost diagnostics) + copies of fig1-8
│   ├── results/                     #   ablation_{metrics,history}.json, ablation_report.txt, baselines/
│   └── weights/                     #   Model checkpoints (not redistributed)
│
├── paper/                           # LaTeX source, PDF and figures of the write-up
│
├── reports/
│   ├── figures/                     # 9 publication figures (300 DPI)
│   ├── tables/                      # LaTeX + CSV benchmark tables
│   └── metrics/                     # complete_evaluation_metrics.json, bootstrap_ci.json, score_intervals.json
│
└── scripts/
    ├── run_final_master_evaluation.py   # Full re-evaluation (needs data + weights)
    ├── train_rf_xgboost.py              # Classical baseline trainer
    ├── generate_model_diagrams.py       # Architecture figure generator
    ├── bootstrap_ci.py                  # 95% intervals from per-family results
    ├── rescore_and_intervals.py         # ROC/PR-AUC and matched-rate intervals (needs data + weights)
    └── verify_results.py                # Recompute reported numbers from committed metrics
```

---

## 11. Reproducibility

**Environment.** Deep models were trained on Kaggle notebooks (Tesla T4 16 GB; Python 3.12.13 per the notebook metadata, PyTorch 2.x); classical baselines and the final evaluation locally (RTX 3050 / CPU; Python 3.13.14 per the notebook metadata). All pipelines fix `SEED=42` (Python, NumPy, PyTorch). Dependency ranges in [`requirements.txt`](requirements.txt) document the library stack; Kaggle images provide compatible versions of all core packages.

**Verify the reported numbers (no data or weights needed):**

```bash
git clone https://github.com/WalidMahmood/dga-detection-generalization.git
cd dga-detection-generalization
pip install -r requirements.txt
python scripts/bootstrap_ci.py       # recomputes the tau = 0.50 intervals
python scripts/verify_results.py     # checks tables & derived claims against the committed results
```

**Inspect the executed runs.** Every notebook in [`training/`](training) is committed with outputs intact — training logs, per-epoch metrics, checkpoint selection, and evaluation cells: baselines (`01`, `02`), Dual-Branch v3 (`03_dual_branch_v3`), ModernBERT fine-tune (`04_modernbert_finetune`), Dual-Branch Coherent (`05_dual_branch_coherent`), and the frozen test benchmark (`06_final_test_evaluation`); the two earlier executed experiments (v2 gate fix, A1 mean-pool; validation only) are in [`training/experiments/`](training/experiments). [`docs/NOTEBOOK_GUIDE.md`](docs/NOTEBOOK_GUIDE.md) maps each file, its hardware, runtime, and artifacts.

**Re-run from scratch.** Three inputs are required and none are redistributed (size/licensing):

1. **Dataset** — the merged LFO corpus is available at [`kaggle.com/datasets/walidmahmood/dga-merged-umudga-rhena`](https://www.kaggle.com/datasets/walidmahmood/dga-merged-umudga-rhena) (the executed notebooks mounted it as `walidmahmood/dga-umudga-rhena-merged`; neither slug was checked online), or rebuild it from the public sources listed in [`docs/DATASETS.md`](docs/DATASETS.md) with `build_dataset.py` (set `DGA_DATA_ROOT` to your working directory). Caveat: as committed, `build_dataset.py` also drops cross-split duplicate SLDs, which the shipped CSVs keep, so a rebuild will not reproduce them row for row (not tested).
2. **FastText** — `cc.en.300.bin` (FacebookAI, via fastText.cc).
3. **Weights** — checkpoints (`training/weights/`) are reproducible by running the notebooks in order; they are not committed.

Then: `python scripts/run_final_master_evaluation.py` regenerates the figures, tables, and metrics from the trained checkpoints, and `python scripts/rescore_and_intervals.py` the per-domain scores and their intervals.

---

## 12. Citation

A conference-formatted write-up of this study is in [`paper/paper.tex`](paper/paper.tex) (LaTeX source, self-contained with figures; no PDF is committed, so build it locally).

If this work or the benchmark protocol is useful to you, please cite:

```bibtex
@misc{mahmood2026semantic,
  author       = {Walid Mahmood},
  title        = {Semantic Coherence and Transformer Architectures for Zero-Day Wordlist DGA Detection},
  year         = {2026},
  howpublished = {\url{https://github.com/WalidMahmood/dga-detection-generalization}},
  note         = {Leave-Families-Out benchmark of 7 systems on 1.3M domains; Dual-Branch Coherent (0.73M) vs ModernBERT (149.6M)}
}
```

Machine-readable metadata: [`CITATION.cff`](CITATION.cff).

---

## 13. References

1. A. Drichel, J. von Brandt, U. Meyer. *Detecting Unknown DGAs without Context Information.* ACM ARES 2022, arXiv:2205.14940 (DOI 10.1145/3538969.3538990). — the 19.444% zero-day floor (median F1 of the "Regex – Error Detection" approach; five-fold cross-validated leave-one-group-out over 94 DGArchive families).
2. R. Leyva La O, C. A. Catania, R. Gonzalez. *Expert Selection for Wordlist-Based DGA Detection: A Systematic Evaluation.* Manuscript under review (2025); figures taken from the authors' Hugging Face model card `Reynier/moe-wordlist-dga-models`. — the 80.9%/84.6% wordlist-trained ceiling; source of the `moe-wordlist-dga-models` dataset. (Earlier drafts cited this as IEEE Latin America Transactions 24(1), 2026; no such publication could be verified.)
3. D. Plohmann, K. Yakdan, M. Klatt, J. Bader, E. Gerhards-Padilla. *A Comprehensive Measurement Study of Domain Generating Malware.* USENIX Security 2016, pp. 263–278. — taxonomy of DGA seed types including wordlist-based DGAs. (An earlier draft attributed a "low wordlist entropy" finding to it; that could not be verified and is not reproduced in this repo's data.)
4. M. Zago, M. Gil Pérez, G. Martínez Pérez. *UMUDGA: A Dataset for Profiling Algorithmically Generated Domain Names in Botnet Detection.* Data in Brief 30, 2020 + Computers & Security 92, 2020.
5. P. Lison, V. Mavroeidis. *Automatic Detection of Malware-Generated Domains with Recurrent Neural Models.* NISK 2017. — matsnu recall 0.158 in a joint 61-family char-GRU.
6. J. J. Koh, B. Rhodes. *Inline Detection of Domain Generation Algorithms with Context-Sensitive Word Embeddings.* IEEE Big Data 2018, pp. 2966–2971. — frozen ELMo embeddings + `wordninja` segmentation after TLD stripping; the semantic-predecessor approach (30–90 labeled DGA examples; 89.5% matsnu detection at 1:1,000 FPR with 30).
7. B. Cebere, J. Flueren, S. Sebastián, D. Plohmann, C. Rossow. *Down to Earth! Guidelines for DGA-Based Malware Detection.* RAID 2024 (DOI 10.1145/3678890.3678913). — meta-analysis of 38 DGA detection papers against nine practicality assumptions; concludes most approaches rest on a fragile basis.
8. P. Bojanowski, E. Grave, A. Joulin, T. Mikolov. *Enriching Word Vectors with Subword Information.* TACL 5, 2017. — FastText.
9. B. Warner, A. Chaffin, B. Clavié, O. Weller, et al. *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* (ModernBERT). arXiv:2412.13663, 2024.
