# Findings — Evidence Index

Every headline claim in the README, traced to its numbers and artifacts. All test-set figures come from a single frozen evaluation pass over `test_unseen.csv` (19,998 domains), committed in [`reports/metrics/complete_evaluation_metrics.json`](../reports/metrics/complete_evaluation_metrics.json) and reproduced by `scripts/verify_results.py`.

Numbering note: README §6 numbers its findings F1–F7 differently (README F6 = the ensemble paragraph, which lives under F4 here; README F7 = this file's F6; this file's F7 is the literature-gap statement and has no README counterpart).

---

## F1. Classical lexical features recover little of the unseen wordlist families

**Claim:** Handcrafted lexical statistics (Shannon entropy, vowel/consonant ratios, common-bigram/trigram ratios, length) recover little of the unseen wordlist families.

**Numbers (frozen test set):**

| Model | Wordlist macro-recall | `matsnu` recall | Non-wordlist macro-recall |
|---|---:|---:|---:|
| Random Forest | 11.67% | 9.25% (185/2,000) | 93.45% |
| XGBoost | 6.93% | 0.95% (19/2,000) | 94.03% |

The same feature sets perform well on the unseen non-wordlist families (93–94%), so the weakness is specific to the wordlist class. The Random Forest was fit on a 100k-row sample of train (XGBoost on all 1.26M rows). Entropy is not lower for wordlist DGAs in this data: on the preprocessed SLDs, wordlist-DGA mean Shannon entropy is 3.20 bits (train) vs 2.81 for benign (computed on `data/processed/train.csv`), so the baselines' failure is not explained by wordlist DGAs sitting below benign entropy.

**Evidence:** `benchmark_comparison` and `detailed_metrics` in the metrics JSON; feature-importance analyses in [`training/figures/`](../training/figures) (`rf_feature_permutation.png`, `xgb_feature_gain.png`); threshold trade-off in `fig6_threshold_tradeoff_curves.png`.

---

## F2. The Coherent model beats v3 with 6× fewer parameters, but this is not a controlled ablation

**Claim:** The Coherent model (explicit 6D coherence vector, 0.73M) scores higher than Dual-Branch v3 (4.39M) on unseen wordlist families. The two runs differ in more than the coherence vector, so the gain is not attributable to it alone.

**Numbers:**

| | Dual-Branch v3 | Dual-Branch Coherent | Δ |
|---|---:|---:|---:|
| Parameters | 4.39M | 0.73M | **−6.0×** |
| Wordlist macro-recall | 25.57% | 31.03% | **+5.46 pts (+21.4% relative)** |
| `matsnu` recall | 15.70% | 17.60% | +1.90 pts |
| `ngioweb` recall | 49.85% | 57.10% | +7.25 pts |
| Binary F1 | 0.6516 | 0.6799 | +0.028 |
| ROC-AUC | 0.7440 | 0.7671 | +0.023 |

**Confounds (from the notebooks):** v3 = 2-layer char BiLSTM (hidden 320), dropout 0.5, AdamW lr 1e-4 (wd 5e-4), batch 64 × 2 accumulation, sampler weight 6.0, 0.60 non-wordlist floor enforced, up to 20 epochs (early-stopped at 8). Coherent = 1-layer char BiLSTM (hidden 128), dropout 0.4, AdamW lr 3e-4 (wd 1e-4), batch 128, sampler weight 5.2, no floor, 8 epochs. The non-wordlist guardrail families also differ (v3's covers `kraken`, `ranbyus`, `zeus-newgoz`; the Coherent notebook prints non-wordlist recall over `ranbyus` and `zeus-newgoz` only). Both best checkpoints are epoch 1; one seed each. The smaller size shows the gain is not explained by extra capacity; it does not isolate the coherence vector. The improvement spans families (`ngioweb` +7.25, `matsnu` +1.90, `pizd` +7.25 points) rather than a single outlier.

**Evidence:** master table + `detailed_metrics` in the JSON; architecture comparison in `reports/figures/model_architectures_comparison.png`; the hypothesis-verification cell inside the executed [`training/05_dual_branch_coherent.ipynb`](../training/05_dual_branch_coherent.ipynb). That cell prints 8 hand-picked domains and is weak support for the premise: benign `fishing-shop` has min-cos 0.22 and `thebankroll` mean 0.12, against `sugar-claim-mouse` −0.02 and `fieldmarry` 0.01, but benign `apple-tshirt` (min 0.07, mean 0.12) overlaps `father-base-bus` (0.05 / 0.12) and `applefriends` (0.09).

---

## F3. The `matsnu` result — 0.73M beats 149.6M ModernBERT on one zero-day family

**Claim:** On `matsnu` (91% of its SLDs contain one or two hyphens between dictionary words), the 0.73M Dual-Branch Coherent detects more domains than the fine-tuned 149.6M ModernBERT under a fully blind protocol (one seed, one family).

**Numbers:**

| Model | `matsnu` recall | Detections (of 2,000) |
|---|---:|---:|
| Dual-Branch Coherent (0.73M) | **17.60%** | **352** |
| ModernBERT-Base (149.6M) | 14.15% | 283 |
| Relative gain | | **+24.4%** (69 additional detections) |

**Mechanism: not established.** An earlier version of this page described `matsnu` as undelimited concatenations (`sugarmouse`) that ModernBERT's BPE tokenizer renders as fluent subwords while near-zero FastText similarity exposes them. Nothing on disk supports that: the test CSV shows 91.3% of `matsnu` SLDs with 1–2 hyphens (e.g. `link-negotiate`, `gate-lunch-chapter`; the Coherent notebook's own examples are hyphenated), the Coherent segmenter splits on hyphens before `wordninja`, no tokenizer or feature ablation was run, and the coherence values printed in the notebook overlap between benign and DGA domains (see F2). `ngioweb` is 68% hyphenated pronounceable pseudo-words and `pizd` has no hyphens at all, so "hyphen-delimited vs unseparated" does not separate the families where the ranking reverses (`ngioweb`: ModernBERT 68.25% vs Coherent 57.10%; `pizd`: 22.65% vs 18.40%).

**Evidence:** `per_family_breakdown` in the JSON; `fig4_per_family_recall_barchart.png`; Table IV in `reports/tables/final_test_detailed_metrics.csv`.

---

## F4. ModernBERT wins overall — stated as part of the result

**Claim:** The transformer dominates aggregate and specificity metrics.

**Numbers:** Best F1 (0.7372 vs 0.6799), ROC-AUC (0.8330 vs 0.7671), PR-AUC (0.8787), benign specificity 95.56% (444 FP / 9,998) vs 86.23% (1,377 FP), MCC 0.6025, accuracy 78.26%.

**Interpretation (hypothesis):** web-scale pretraining may give ModernBERT a better model of legitimate naming conventions; no error analysis of the false positives was run, so this is untested. On the measured numbers: **ModernBERT = best aggregate metrics at τ = 0.50; Coherent = highest wordlist recall per parameter; Ensemble 2 does not beat ModernBERT on wordlist macro-recall (34.25% vs 35.02%), specificity (94.88% vs 95.56%; 512 vs 444 FP), F1 or AUC, and is higher only on non-wordlist recall (100.00% vs 99.90%).** Ensemble 1 (BERT + v3) is lower than ModernBERT on the same measures (WL macro 32.88%, specificity 94.84%, F1 0.7244, AUC 0.7977). No threshold tuning or deployment evaluation was run.

**Evidence:** `detailed_metrics` in the JSON; `fig3_confusion_matrices_grid.png`, `fig7_error_breakdown_donuts.png`, `fig8_radar_model_profile.png`.

---

## F5. Efficiency per parameter

**Claim:** Wordlist recall per million parameters differs by ~180× between the proposed model and ModernBERT.

**Numbers:**

| Model | Params | WL macro-recall | Recall / M-Param |
|---|---:|---:|---:|
| Dual-Branch Coherent | 0.73M | 31.03% | 42.51 |
| Dual-Branch v3 | 4.39M | 25.57% | 5.82 |
| ModernBERT-Base | 149.6M | 35.02% | 0.23 |

Parameter counts exclude the frozen FastText `cc.en.300.bin` (7.24 GB) that both dual-branch models load at inference, so this is a per-parameter comparison, not a deployment-size or CPU-feasibility claim; no latency or memory benchmark was run.

**Evidence:** derived from `benchmark_comparison`; parameter counts: v3 4,389,762 (strict load of `dual_branch_best.pt`), Coherent 729,026 (printed by its notebook), ModernBERT 149,606,402 (sum of tensor shapes in `model.safetensors`).

---

## F6. Validation wordlist recall did not predict test wordlist recall for the dual-branch models

**Claim (revised):** Checkpoints were selected on `val_wordlist_macro_recall` (3 validation wordlist families the models never train on). The validation → test numbers below do **not** show that this selection picks structure that transfers; only ModernBERT improves on the unseen test families.

**Numbers (validation → frozen test):**

| Model | Val WL macro | Test WL macro | Δ |
|---|---:|---:|---:|
| Random Forest | 21.77% | 11.67% | ↓10.10 |
| XGBoost | 16.17% | 6.93% | ↓9.24 |
| Dual-Branch v3 | 38.92% | 25.57% | ↓13.35 |
| Dual-Branch Coherent | 34.84% | 31.03% | ↓3.81 |
| ModernBERT-Base | 26.05% | 35.02% | ↑8.97 |

The validation ordering (v3 > Coherent > ModernBERT) is the reverse of the test ordering (ModernBERT > Coherent > v3). Both dual-branch checkpoints are epoch 1 of their runs (validation wordlist recall stayed below the epoch-1 value in every later epoch of both runs), and ModernBERT's is step 6,000 (epoch 0.61). Each number is a single seed; the validation score rests on 3 families × 2,000 domains. The validation ordering is therefore weak evidence about test behaviour.

**Evidence:** validation metrics in each executed training notebook's final cells (`03_dual_branch_v3`, `04_modernbert_finetune`, `05_dual_branch_coherent`, `01`/`02` and `training/results/baselines/*.json`); test metrics in the JSON; Table V in `reports/tables/`.

---

## F7. Published wordlist-DGA scores were measured with other wordlist families in training (not tested here)

**Claim (as stated in the literature review, not tested by this repo):** the published "unseen" numbers were measured with eight other wordlist families in training; this repo's blind protocol removes that condition. Whether it *inflates* the published numbers is not measured: no model here was trained with versus without wordlist families.

**Numbers:** Leyva La O et al. (2025, under review; model card) report 80.9% F1 (ModernBERT) / 84.6% (DomBertUrl) while training on eight wordlist families including `matsnu`, `suppobox`, `manuelita`, and holding out `bigviktor`, `ngioweb`, `pizd`. In this study's benchmark, ModernBERT fine-tuned on this repo's own split (which still includes six wordlist families in training) achieves 45.45% recall on `ngioweb`+`pizd` and 14.15% on `matsnu`. These are different metrics (recall vs F1), splits and training sets, so the gap between 80.9% and 45.45% is not a measure of a leakage effect.

**Caveat:** F1 vs recall and family-mix differences (the cited study also held out `bigviktor`, which is a validation family here) make the two numbers non-comparable (see Limitations in the README). The qualitative point — that dictionary-in-training changes the problem — is a hypothesis this repo does not test.

**Evidence:** README §2 and §5 anchors; [`docs/LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) §4–5 (source figures as recorded there; not re-checked against the papers in this audit).
