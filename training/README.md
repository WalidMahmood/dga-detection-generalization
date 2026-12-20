# Training — Baselines, Architectures & Final Benchmark

Each notebook trains on the 32-family train split, validates on the 6 held-out val-unseen families, and never touches `test_unseen.csv` until the final evaluation script (`scripts/run_final_master_evaluation.py`). All notebooks are committed **executed** (outputs intact); see [`docs/NOTEBOOK_GUIDE.md`](../docs/NOTEBOOK_GUIDE.md) for the full map, environments, and engineering log.

## Notebooks

| # | Notebook | Model | Hardware | Artifacts |
|---|----------|-------|----------|-----------|
| 01 | `01_rf_baseline.ipynb` | Random Forest (100 trees, class-weighted, 11 lexical features; fit on a 100k-row sample of train) | Local CPU | `weights/rf_best.pkl`, `results/baselines/rf_metrics.json`, `figures/rf_*.png` |
| 02 | `02_xgboost_baseline.ipynb` | XGBoost (400 trees, depth 8, lr 0.05, `hist` on GPU) | Local RTX 3050 | `weights/xgb_best.pkl`, `results/baselines/xgb_metrics.json`, `figures/xgb_*.png` |
| 03 | `03_dual_branch_v3.ipynb` | Dual-Branch v3 (4.39M): char BiLSTM + FastText word-sequence BiLSTM, gated fusion | Kaggle T4 16 GB, FP32, effective batch 128 | `weights/dual_branch_best.pt` |
| 04 | `04_modernbert_finetune.ipynb` | ModernBERT-Base (149.6M) fine-tune, configured 4 epochs, scored at checkpoint-6000 (epoch 0.61), AdamW lr 3e-5, FP16 | Kaggle T4 16 GB | `weights/modernbertweights/` (HF format) |
| 05 | `05_dual_branch_coherent.ipynb` | **Dual-Branch Coherent (0.73M)**: smaller char encoder (1-layer BiLSTM, hidden 128) + word BiLSTM + explicit 6D FastText pairwise-cosine coherence vector | Kaggle T4 16 GB | `weights/dual_branch_coherent_best.pt` |
| 06 | `06_final_test_evaluation.ipynb` | Displays the frozen test-unseen benchmark of all 7 systems from `reports/` (loads no model and no test CSV; the evaluation pass is `scripts/run_final_master_evaluation.py`) | Local | reads `reports/{figures,tables,metrics}/` |
| — | `experiments/06_ablation_v3_plus_coherence.ipynb` | Ablation: v3 with only the coherence branch added (4.41M); trains and scores itself on val and test | Kaggle T4 16 GB | `results/ablation_{metrics,history}.json`, `results/ablation_report.txt`; weights not committed |
| — | `experiments/v2_gate_fix.ipynb`, `experiments/a1_mean_pool.ipynb` | Earlier executed dual-branch runs (validation only, no test scoring) | Kaggle T4 16 GB | not kept |

## Results by notebook

Wordlist macro-recall at τ = 0.50, as printed by the executed notebooks. **Val** = val-unseen (`suppobox`, `bigviktor`, `manuelita`), best saved checkpoint; **Test** = test-unseen overall wordlist macro (`ngioweb`, `pizd`, `matsnu`), one pass by `scripts/run_final_master_evaluation.py`.

| Notebook | Model | Params | Val WL macro @0.5 | Test WL macro @0.5 | Weights file |
|----------|-------|-------:|:-----------------:|:------------------:|--------------|
| `01_rf_baseline.ipynb` | Random Forest, 11 lexical features (fit on a 100k-row sample) | — | 0.2177 | 0.117 | `weights/rf_best.pkl` |
| `02_xgboost_baseline.ipynb` | XGBoost, 11 lexical features | — | 0.1617 | 0.069 | `weights/xgb_best.pkl` |
| `03_dual_branch_v3.ipynb` | Dual-Branch v3 | 4,389,762 | 0.3892 | 0.256 | `weights/dual_branch_best.pt` |
| `04_modernbert_finetune.ipynb` | ModernBERT-Base, scored at checkpoint-6000 (epoch 0.61) | 149.6M | 0.2605 | 0.350 | `weights/modernbertweights/training_weights/modernbert_best/` |
| `05_dual_branch_coherent.ipynb` | Dual-Branch Coherent | 729,026 | 0.3484 | 0.310 | `weights/dual_branch_coherent_best.pt` |
| `experiments/06_ablation_v3_plus_coherence.ipynb` | Ablation: v3 + coherence branch (scored in its own notebook) | 4,410,818 | 0.3516 | 0.289 | not committed |
| `experiments/v2_gate_fix.ipynb` | Earlier experiment: dual-branch with the gate fix | 4,389,762 | 0.3214 | — | not kept |
| `experiments/a1_mean_pool.ipynb` | Earlier experiment: dual-branch, mean-pooled word branch | 4,025,601 | 0.2727 | — | not kept |

Notes: weights are not committed. `weights/dual_branch_best.pt` was re-scored on val-unseen and reproduces the v3 notebook's 0.3892 exactly (strict `load_state_dict` into the notebook's own class, 4,389,762 parameters). ModernBERT was configured for 4 epochs (39,368 steps) but the scored model is the step-6000 checkpoint, selected on val wordlist macro-recall; `modernbert_best/` is byte-identical to `checkpoint-6000`. The two experiments were validation-only runs and were never scored on test-unseen. ModernBERT's 149.6M is the sum of tensor shapes in `model.safetensors` (149,606,402 parameters, 138 F32 tensors) and is the single size used throughout this repo.

## Shared protocol

- **Checkpoint criterion:** macro recall on the val-unseen *wordlist* families (`suppobox`, `bigviktor`, `manuelita`), for the three deep models; only v3 enforces a non-wordlist floor (0.60) — rationale in [`docs/METHODOLOGY.md`](../docs/METHODOLOGY.md) §5. RF and XGBoost are single fits.
- **Sampling (dual-branch models):** weighted sampler, wordlist rows weighted 6.0 (v3) / 5.2 (Coherent); ≈39% / ≈35% of sampled rows are wordlist (not an exact 1:1).
- **Determinism:** `SEED=42` across Python/NumPy/PyTorch; char-dropout 5% (train only) and soft targets 0.05/0.95 in the two dual-branch models (not ModernBERT).
- **FastText:** `cc.en.300.bin`, frozen — never fine-tuned.
- **Test discipline:** none of the seven systems' training notebooks loads `test_unseen.csv`; it is read in `scripts/run_final_master_evaluation.py` (notebook 06 only displays that script's saved outputs). The later ablation notebook loads it (row counts, and a dry run of the reporting code on a few hundred rows with untrained weights) and scores its own model on it after training; its checkpoint selection uses validation only.

## What the baseline notebooks print

For **both train and val** (so overfitting is visible): per-class `classification_report`, accuracy, F1, ROC-AUC, PR-AUC, confusion matrices (`*_confusion_{train,val}.png`), ROC + PR curves (`*_curves_{train,val}.png`), per-family recall bars on val (wordlist vs non-wordlist color-coded), correlation heatmap, impurity/gain + permutation + SHAP importances (`*_feature_*.png`).

## Reproducing

1. Mount the dataset (see [`docs/DATASETS.md`](../docs/DATASETS.md)) and place `cc.en.300.bin` on the path.
2. Run notebooks in order 01 → 02 → 03 → 04 → 05 on a ≥16 GB GPU (deep models ran on Kaggle T4); notebook 06 then displays the saved benchmark outputs.
3. Or regenerate all figures/tables/metrics from checkpoints with `scripts/run_final_master_evaluation.py`, and verify the published numbers with `scripts/verify_results.py`.

Model weights are reproducible from the notebooks and are not committed to the repository.
