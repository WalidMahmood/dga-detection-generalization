# Findings — Evidence Index

Every headline claim in the README, traced to its numbers and artifacts. The test-set figures of the seven systems come from a single frozen evaluation pass over `test_unseen.csv` (19,998 domains), committed in [`reports/metrics/complete_evaluation_metrics.json`](../reports/metrics/complete_evaluation_metrics.json); the ablation model (F8) was scored later by its own notebook. `scripts/verify_results.py` checks both. 95% bootstrap intervals for every threshold metric are in [`reports/metrics/bootstrap_ci.json`](../reports/metrics/bootstrap_ci.json) and README §5; ROC-AUC, PR-AUC and matched-false-positive-rate intervals are in [`reports/metrics/score_intervals.json`](../reports/metrics/score_intervals.json). All intervals cover test-set sampling noise only, not training-run noise.

Numbering note: README §6 numbers its findings F1–F7 differently (README F6 = the ensemble paragraph, which lives under F4 here; README F7 = this file's F6; this file's F7 is the literature-gap statement and has no README counterpart; F8 is the same in both).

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

**Confounds (from the notebooks):** v3 = 2-layer char BiLSTM (hidden 320), dropout 0.5, AdamW lr 1e-4 (wd 5e-4), batch 64 × 2 accumulation, sampler weight 6.0, 0.60 non-wordlist floor enforced, up to 20 epochs (early-stopped at 8). Coherent = 1-layer char BiLSTM (hidden 128), dropout 0.4, AdamW lr 3e-4 (wd 1e-4), batch 128, sampler weight 5.2, no floor, 8 epochs. The non-wordlist guardrail families also differ (v3's covers `kraken`, `ranbyus`, `zeus-newgoz`; the Coherent notebook prints non-wordlist recall over `ranbyus` and `zeus-newgoz` only). Both best checkpoints are epoch 1; one seed each. The smaller size shows the gain is not explained by extra capacity; it does not isolate the coherence vector (F8 changes only that). The improvement spans families (`ngioweb` +7.25, `matsnu` +1.90, `pizd` +7.25 points) rather than a single outlier. At matched false-positive rates it holds on test from 4.44% up and not on validation (README §5).

**Evidence:** master table + `detailed_metrics` in the JSON; architecture comparison in `reports/figures/model_architectures_comparison.png`; the hypothesis-verification cell inside the executed [`training/05_dual_branch_coherent.ipynb`](../training/05_dual_branch_coherent.ipynb). That cell prints 8 hand-picked domains and is weak support for the premise: benign `fishing-shop` has min-cos 0.22 and `thebankroll` mean 0.12, against `sugar-claim-mouse` −0.02 and `fieldmarry` 0.01, but benign `apple-tshirt` (min 0.07, mean 0.12) overlaps `father-base-bus` (0.05 / 0.12) and `applefriends` (0.09).

---

## F3. The `matsnu` lead of the 0.73M model over ModernBERT is an operating-point effect

**Claim:** At τ = 0.50 the 0.73M Dual-Branch Coherent detects more `matsnu` domains than the fine-tuned 149.6M ModernBERT, but only because it runs at about three times the false-positive rate. At matched rates ModernBERT is level or ahead. An earlier version of this page presented the τ = 0.50 figures as a win for the small model.

**Numbers at τ = 0.50:**

| Model | `matsnu` recall | Detections (of 2,000) | False-positive rate |
|---|---:|---:|---:|
| Dual-Branch Coherent (0.73M) | 17.60% | 352 | 13.77% |
| ModernBERT-Base (149.6M) | 14.15% | 283 | 4.44% |

**Numbers at matched false-positive rate** (test `matsnu` recall, 95% intervals; differences are paired):

| False-positive rate | ModernBERT | Coherent | Coherent − ModernBERT |
|---|---:|---:|---:|
| 1% | 4.00% (2.9–5.2) | 4.40% (3.4–5.5) | +0.40 (-0.85 to +1.65) |
| 4.44% | 14.25% (12.0–16.1) | 10.35% (9.0–11.8) | -3.90 (-5.70 to -1.60) |
| 13.77% | 29.15% (27.0–31.2) | 17.60% (16.0–19.4) | -11.55 (-13.45 to -9.50) |
| 14.45% | 29.70% (27.7–32.2) | 17.85% (16.2–19.7) | -11.85 (-14.10 to -9.85) |

**Mechanism: not studied.** `matsnu` SLDs are mostly hyphen-joined (91.3% have 1–2 hyphens, e.g. `link-negotiate`, `gate-lunch-chapter`), the Coherent segmenter splits on hyphens before `wordninja`, no tokenizer analysis was run, the one-change ablation (F8) did not raise `matsnu` recall, and the coherence values printed in the notebook overlap between benign and DGA domains (see F2). On `ngioweb` and `pizd` ModernBERT is ahead at τ = 0.50 and further ahead at matched rates.

**Evidence:** `per_family_breakdown` in the metrics JSON; `matched_fpr` and `paired_differences` in [`score_intervals.json`](../reports/metrics/score_intervals.json), written by `scripts/rescore_and_intervals.py`.

---

## F4. ModernBERT wins overall — stated as part of the result

**Claim:** The transformer dominates aggregate and specificity metrics.

**Numbers:** Best F1 (0.7372 vs 0.6799), ROC-AUC (0.8330 vs 0.7671), PR-AUC (0.8787), benign specificity 95.56% (444 FP / 9,998) vs 86.23% (1,377 FP), MCC 0.6025, accuracy 78.26%.

**Interpretation (hypothesis):** web-scale pretraining may give ModernBERT a better model of legitimate naming conventions; no error analysis of the false positives was run, so this is untested. On the measured numbers: **ModernBERT = best aggregate metrics at τ = 0.50 and highest wordlist macro-recall at every matched false-positive rate checked; Coherent = highest wordlist recall per parameter at τ = 0.50; Ensemble 2 does not beat ModernBERT on wordlist macro-recall (34.25% vs 35.02%), specificity (94.88% vs 95.56%; 512 vs 444 FP), F1 or AUC, and is higher only on non-wordlist recall (100.00% vs 99.90%).** Ensemble 1 (BERT + v3) is lower than ModernBERT on the same measures (WL macro 32.88%, specificity 94.84%, F1 0.7244, AUC 0.7977). No threshold tuning or deployment evaluation was run.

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

Parameter counts exclude the frozen FastText `cc.en.300.bin` (7.24 GB) that both dual-branch models load at inference, so this is a per-parameter comparison, not a deployment-size or CPU-feasibility claim; no latency or memory benchmark was run. At ModernBERT's 4.44% false-positive rate Coherent's wordlist macro-recall is 15.22% against 35.08%, which roughly halves the ratio.

**Evidence:** derived from `benchmark_comparison`; parameter counts: v3 4,389,762 (strict load of `dual_branch_best.pt`), Coherent 729,026 (printed by its notebook), ModernBERT 149,606,402 (sum of tensor shapes in `model.safetensors`).

---

## F6. At τ = 0.50 validation wordlist recall did not predict test wordlist recall; at matched rates ModernBERT is first on both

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

**At matched false-positive rates** much of the reversal disappears. ModernBERT's validation false-positive rate at τ = 0.50 is 4.58% against v3's 15.03%. Held to common rates it is first on both splits:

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

v3 and Coherent still change places between the splits. Overall validation ROC-AUC, which also counts the non-wordlist families, ranks v3 (0.7868) above ModernBERT (0.7683), the reverse of test.

**Evidence:** validation metrics in each executed training notebook's final cells (`03_dual_branch_v3`, `04_modernbert_finetune`, `05_dual_branch_coherent`, `01`/`02` and `training/results/baselines/*.json`); test metrics in the JSON; Table V in `reports/tables/`.

---

## F7. Published wordlist-DGA scores were measured with other wordlist families in training (not tested here)

**Claim (as stated in the literature review, not tested by this repo):** the published "unseen" numbers were measured with eight other wordlist families in training; this repo's blind protocol removes that condition. Whether it *inflates* the published numbers is not measured: no model here was trained with versus without wordlist families.

**Numbers:** Leyva La O et al. (2025, under review; model card) report 80.9% F1 (ModernBERT) / 84.6% (DomBertUrl) while training on eight wordlist families including `matsnu`, `suppobox`, `manuelita`, and holding out `bigviktor`, `ngioweb`, `pizd`. In this study's benchmark, ModernBERT fine-tuned on this repo's own split (which still includes six wordlist families in training) achieves 45.45% recall on `ngioweb`+`pizd` and 14.15% on `matsnu`. These are different metrics (recall vs F1), splits and training sets, so the gap between 80.9% and 45.45% is not a measure of a leakage effect.

**Caveat:** F1 vs recall and family-mix differences (the cited study also held out `bigviktor`, which is a validation family here) make the two numbers non-comparable (see Limitations in the README). The qualitative point — that dictionary-in-training changes the problem — is a hypothesis this repo does not test.

**Evidence:** README §2 and §5 anchors; [`docs/LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md) §4–5 (source figures as recorded there; not re-checked against the papers in this audit).

---

## F8. A one-change ablation does not show that the coherence branch helps

**Claim:** Adding only Coherent's coherence branch to v3 helped on test `ngioweb` and `pizd`, not on `matsnu`, and did not help consistently on validation.

**Numbers** (95% bootstrap intervals in parentheses):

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

Test recall at a matched benign false-positive rate:

| False-positive rate | System | `ngioweb` | `pizd` | `matsnu` | WL macro |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1% | Dual-Branch v3 | 4.00% (2.9–5.5) | 0.15% (0.0–0.4) | 3.35% (2.5–4.3) | 2.50% (2.0–3.2) |
| 1% | v3 + coherence (ablation) | 4.35% (2.8–5.7) | 1.05% (0.5–1.7) | 3.25% (2.4–4.2) | 2.88% (2.1–3.6) |
| 4.44% | Dual-Branch v3 | 19.75% (17.6–21.9) | 2.35% (1.7–3.1) | 8.95% (7.7–10.3) | 10.35% (9.4–11.4) |
| 4.44% | v3 + coherence (ablation) | 28.10% (25.1–31.1) | 5.75% (4.5–7.0) | 9.15% (7.8–10.5) | 14.33% (12.9–15.8) |
| 13.77% | Dual-Branch v3 | 48.20% (45.2–51.0) | 10.30% (8.7–12.0) | 15.30% (13.7–17.0) | 24.60% (23.1–26.1) |
| 13.77% | v3 + coherence (ablation) | 59.40% (56.8–61.9) | 16.15% (14.2–17.8) | 14.70% (13.1–16.3) | 30.08% (28.7–31.3) |
| 14.45% | Dual-Branch v3 | 49.85% (47.1–52.5) | 11.15% (9.7–13.1) | 15.70% (14.1–17.3) | 25.57% (24.2–27.0) |
| 14.45% | v3 + coherence (ablation) | 60.55% (58.1–63.7) | 16.45% (14.8–18.3) | 14.95% (13.4–16.6) | 30.65% (29.5–32.2) |

On validation at matched rates the ablation model is ahead of v3 at 1% (by 2.40 points of wordlist macro-recall, 1.18–3.23), level at 4.44–10%, and behind at 13.41–15.03% (by 2.15 at v3's rate, 1.20–3.20).

**Caveats:** one run per arm; the same seed value does not give the same initial weights or batch order once parameters are added; the run used a later software stack (PyTorch 2.11, Python 3.13) than v3 (Python 3.12.13, library versions not recorded); it was run after the test results were known.

**Evidence:** [`training/experiments/06_ablation_v3_plus_coherence.ipynb`](../training/experiments/06_ablation_v3_plus_coherence.ipynb), [`training/results/ablation_metrics.json`](../training/results/ablation_metrics.json), `scripts/bootstrap_ci.py`, `scripts/rescore_and_intervals.py`.
