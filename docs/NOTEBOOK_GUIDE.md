# Notebook Guide — Executed Runs, Environments & Artifacts

Every notebook in [`training/`](../training) is committed **with its outputs intact** — these are the actual runs behind every number in this repository. This page maps each file to its role, hardware, and artifacts.

---

## 1. The canonical runs

| Notebook | Role | Status | Hardware | Key result recorded in outputs |
|---|---|---|---|---|
| `01_rf_baseline.ipynb` | Random Forest on 11 lexical features | Executed (local) | CPU | val WL macro-recall 21.77% |
| `02_xgboost_baseline.ipynb` | XGBoost on the same features | Executed (local) | RTX 3050 (GPU `hist`) | val WL macro-recall 16.17% |
| `03_dual_branch_v3.ipynb` | **Dual-Branch v3 (4.39M)** — char BiLSTM + FastText word-seq BiLSTM, gated fusion | Executed | Kaggle T4 16 GB, FP32 | best val WL macro-recall 38.92% (epoch 1 of early-stopped run), val F1 0.6925 |
| `04_modernbert_finetune.ipynb` | ModernBERT-Base fine-tune (149.6M) on the full 1.26M train split (configured: 4 epochs) | Executed | Kaggle T4 16 GB, FP16 | scored at checkpoint-6000 (epoch 0.61): val F1 0.6493, val WL macro-recall 26.05%, threshold sweep |
| `05_dual_branch_coherent.ipynb` | **Dual-Branch Coherent (0.73M)** — adds the 6D coherence vector | Executed | Kaggle T4 16 GB | best val WL macro-recall 34.84%, non-WL ≈ 1.00 (over `ranbyus` and `zeus-newgoz` only), includes the coherence-hypothesis verification cell (8 hand-picked domains) |
| `06_final_test_evaluation.ipynb` | **Displays** the frozen test-unseen benchmark of all 7 systems (tables, figures) from `reports/`; it loads no model and no test CSV. The evaluation pass itself is `scripts/run_final_master_evaluation.py` | Executed locally (Windows, Python 3.13) | local | the master tables in the README |

**Ablation (added after the benchmark):** `training/experiments/06_ablation_v3_plus_coherence.ipynb` trains v3 with only the coherence branch added (Kaggle T4, Python 3.13.16, PyTorch 2.11; 9 epochs of about 22 minutes, best epoch 2) and scores it on val and test: val WL macro-recall 35.16%, test 28.90%. Outputs: `training/results/ablation_{metrics,history}.json` and `ablation_report.txt`.

Earlier executed experiments, validation only (never scored on test-unseen; their weights are not kept), in [`training/experiments/`](../training/experiments): `v2_gate_fix.ipynb` (the dual-branch with the gate fix, best val WL macro-recall 0.3214) and `a1_mean_pool.ipynb` (the mean-pooled word-branch dual-branch, best val WL macro-recall 0.2727). The earlier code-only companions of 03/04/05 and the byte-identical `FINAL-EVALUATION.ipynb` mirror of 06 were removed in favour of the executed notebooks above; unexecuted development iterations are not tracked.

**Planning-era wording inside the executed notebooks is kept as run.** The markdown of notebooks 01–05 and `experiments/` still contains statements from the planning stage that the verified numbers do not support: references to a local planning file (`CSE427_DGA_MASTER_PLAN.md`) that is not in the repository, the estimate "4.1M" for v3 (the model has 4,389,762 parameters), and "directly comparable to the Leyva 80.9% ceiling" for `ngioweb`/`pizd` (that study reports F1, this repository reports recall). These notebooks were not edited, because their outputs are the record of the runs; where their text and the numbers disagree, the numbers and these docs win. Notebook 06 only displays results; its text was corrected and its figures 5 and 8 were removed (see README §8).

## 2. Datasets & inputs used by every notebook

- `data/processed/{train.csv, val_unseen.csv, test_unseen.csv}` + `char_vocab.json` — locally under `DGA_DATA_ROOT`, on Kaggle mounted from [`walidmahmood/dga-merged-umudga-rhena`](https://www.kaggle.com/datasets/walidmahmood/dga-merged-umudga-rhena) (the executed notebooks print the mount path `walidmahmood/dga-umudga-rhena-merged`; neither slug was checked online), with glob-based auto-discovery fallback.
- `cc.en.300.bin` — FastText 300D (FacebookAI via fastText.cc), frozen during training.
- `answerdotai/ModernBERT-base` at a pinned commit (recorded in `training/weights/modernbertweights/__huggingface_repos__.json`).

## 3. Determinism & shared training setup

- `SEED = 42` seeds `random`, `numpy`, `torch` in every notebook.
- Checkpoint criterion for the three deep models: **val-unseen wordlist macro-recall** (`suppobox`, `bigviktor`, `manuelita`). Only v3 enforces a non-wordlist floor (0.60); the Coherent run only prints non-wordlist recall and ModernBERT has none. RF and XGBoost are single fits with no checkpoint selection.
- Weighted sampling in the two dual-branch notebooks: wordlist rows weighted 6.0 (v3) / 5.2 (Coherent), see [METHODOLOGY.md](METHODOLOGY.md) §4 (the resulting wordlist share is ≈39% / ≈35% of sampled rows, not an exact 1:1).
- Char-level dropout 5% (train only) and soft targets 0.05/0.95 in the two dual-branch models; neither is used for ModernBERT.

## 4. Artifacts produced

| Artifact | Where |
|---|---|
| RF / XGBoost pickles | `training/weights/{rf_best.pkl, xgb_best.pkl}` (not redistributed) |
| Baseline metrics | `training/results/baselines/{rf_metrics.json, xgb_metrics.json}` |
| Baseline QA plots (confusion, curves, SHAP/permutation importance, per-family recall) | `training/figures/{rf_*,xgb_*}.png` (committed) |
| Dual-Branch checkpoints | `training/weights/{dual_branch_best.pt, dual_branch_coherent_best.pt}` |
| ModernBERT fine-tuned model (HF format) | `training/weights/modernbertweights/` |
| Publication figures + LaTeX/CSV tables + master metrics | `reports/{figures,tables,metrics}/` |

## 5. Engineering notes (from the executed logs)

Two debugging episodes are visible in the committed notebooks and are part of the record:

1. **The dead gate.** In an earlier dual-branch revision, the fusion gate was computed but *discarded* (`fused = cat([h_char, h_word])`), making "gated fusion" a plain concat. The fix (`fused = cat([g*h_char, (1-g)*h_word])`, a scalar gate per sample) is what ships in the executed v3 notebook; gate-value diagnostics in that run (mean weight on the char branch 0.195 overall vs 0.230 wordlist / 0.183 non-wordlist) show the gate leaning on the word branch and differing only modestly between the groups.
2. **The `kraken` false-negative cluster.** Persistent `kraken` misses were root-caused to a data artifact, not the model: kraken's raw domains are dynamic-DNS hostnames (`*.mooo.com`, `*.dynserv.com`, `*.yi.org`), which collapse to 499 unique SLDs after TLD stripping (`mooo` 508 rows, `dynserv` 499, `yi` 497 of the 2,000 val rows; verified on `data/processed/val_unseen.csv`). The v3 notebook's comments say the non-wordlist floor was set to 0.60 rather than the 0.85 target because of `kraken`, and that it had previously only printed a warning.

Also documented in the run logs: the fp16 → fp32 + gradient-accumulation switch (effective batch 128) and the train/val F1-gap monitor (target < 0.25) used to control overfitting on the 1.26M-domain corpus.

## 6. Reproducing the runs

See the README [Reproducibility section](../README.md#11-reproducibility): verify reported numbers with `scripts/verify_results.py` (no data or weights needed), or re-run the notebooks in order 01 → 02 → 03 → 04 → 05, then `scripts/run_final_master_evaluation.py` (06 only displays its outputs), with the dataset mounted and `cc.en.300.bin` available. Full re-evaluation from checkpoints: `scripts/run_final_master_evaluation.py`.
