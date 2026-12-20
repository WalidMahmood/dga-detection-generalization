# EDA — Analysis Notebooks

Five executed notebooks (outputs embedded) and 29 figures @300 DPI. `00_comprehensive_eda_report.ipynb` and `00_comprehensive_eda_report_executed.ipynb` are byte-identical copies of one combined report (source of the `report_*.png` figures); notebooks 01–03 below are the split versions.

## Notebooks

| # | Notebook | Purpose | Figures |
|---|----------|---------|---------|
| 00 | `00_comprehensive_eda_report.ipynb` (+ identical `_executed` copy) | Combined raw/processed EDA report | 7 committed (`report_*.png`; it also saves `report_tld_wordcloud.png`, which is not in the repo) |
| 01 | `01_eda_raw.ipynb` | Raw FQDN analysis **before** any cleaning — class balance, family distribution (80/20 imbalance), FQDN length, TLDs, lexical feats (digit/hyphen/vowel/entropy), char & bigram freqs, leakage checks | 9 |
| 02 | `02_preprocessing.ipynb` | Step-by-step pipeline demos on **10 real domains per step**: lowercase → TLD-strip (`tldextract` + private suffixes, mean −4.4 chars: FQDN 16.52 → SLD 12.10) → exact-FQDN dedup (0 cross-split full domains; SLDs can still repeat across splits) → non-ASCII → length filter (99 rows) → train-only vocab (38 chars; the notebook itself reports 3 val characters outside it) → `wordninja` DP segmentation preview (not actually run: the notebook output says `wordninja` was not installed, so every domain printed as one token) → benign caveat | 4 |
| 03 | `03_eda_after_and_comparison.ipynb` | **After + Before/After** comparison — counts retention (>99.99%), length & entropy shifts, char/TLD artefact removal, lexical stability, vocab OOV (0 in train and test; 3 chars in val), per-family retention heatmap, main overlay | 9 |

All notebooks are **executed** (outputs embedded, no error outputs). They read `data/` (not committed); figures are also saved as PNGs.

## Figures

`eda/figures/` — 29 PNGs, 300 DPI (22 listed below plus 7 `report_*.png` from the combined report), ready for LaTeX `\includegraphics`:

- `01_class_balance_raw.png`, `02_family_dist_raw.png`, `03_fqdn_length_raw.png`, `04_tld_dist_raw.png`, `05_lexical_features_raw.png`, `06_entropy_per_family_raw.png`, `07_char_freq_raw.png`, `08_char_per_class_raw.png`, `09_bigram_raw.png`
- `preproc_len_reduction.png`, `preproc_length_cutoffs.png`, `preproc_char_vocab.png`, `preproc_benign_gap.png`
- `before_after_counts.png`, `before_after_family_retention.png`, `before_after_length.png`, `before_after_entropy.png`, `before_after_entropy_scatter.png`, `before_after_char.png`, `before_after_lexical.png`, `before_after_tld_reduction_verify.png`, `before_after_main_length_overlay.png`

Plus CSVs in `data/reports/` for tables: `length_stats_raw_by_family.csv`, `lexical_means_raw_by_family.csv`, `tld_counts_raw.csv`, `before_after_summary.csv`.

## Style

- `seaborn` whitegrid, 150 DPI screen / 300 DPI save, 11pt, consistent palette (`benign #2ecc71`, `dga #e74c3c`, `wordlist #3498db`)
- Every plot saved via `plt.savefig(..., bbox_inches="tight")`
- Tables include both `mean±std` and raw counts

## How to Run

```bash
# From the repository root
jupyter lab eda/
# or headless:
python -m nbconvert --to notebook --execute eda/01_eda_raw.ipynb --output 01_eda_raw_executed.ipynb --allow-errors
```

Dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `tldextract`, `wordninja`, `scikit-learn` (for bigrams), `tabulate` (for markdown tables, optional).

## Key Findings (for your paper)

1. **1:1 balance holds** — Train 1.26M (wordlist = 19% of the DGA rows, 9.5% of all rows), Val 24k, Test 20k.
2. **Lengths informative** — raw FQDN median 17 (DGA) vs 14 (benign); after TLD strip, SLD median 12 vs 10; wordlist DGA SLDs are longer still (mean 15.6 vs 10.3 benign in train).
3. **TLD shortcut removed** — Raw TLDs dominated `.com`; stripping removes spurious signal.
4. **No full-domain leakage** — 0 exact-FQDN cross-split duplicates despite 100% pizd overlap. This is at the full-domain level only: 1,311 val-unseen and 974 test-unseen SLDs also occur in train, and 73 SLDs occur in both val-unseen and test-unseen.
5. **Lexical signals preserved** — digit/hyphen/vowel ratios barely change after TLD strip (digit 0.0416 → 0.0411, hyphen 0.0066 → 0.0064). Raw-FQDN entropy is higher for DGA than benign (3.52 vs 3.30) and stays higher after the strip (SLD 3.16 vs 2.81); within DGA families entropy varies widely (raw: `deception` 2.92 to `dyre` 3.90), and `matsnu`, `ngioweb`, `rovnix`, `banjori` are among the higher ones, so "wordlist families have lower entropy" does not hold in this data.
6. **Preprocessing minimal** — Only 99 rows dropped (0.0076%, all single-character SLDs); vocab 38 chars, OOV 0 in train and test (3 chars in 2 val rows).

Next: `data/processed/*.csv` are the canonical inputs for baselines & dual-branch.
