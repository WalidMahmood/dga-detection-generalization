# DATA READINESS EVALUATION FOR TRAINING
## Leave-Families-Out Split v2 — Validation Report

> **Scope note (audit):** this is a pre-training snapshot dated 2026-08-29. §§1–9 describe the data and were re-checked against `data/processed/*.csv` (corrections are inline). §§10–15 are the plan as it stood then, not what was run: the checkpoint criterion actually used was val wordlist *macro-recall* (not macro-F1), the fusion became a gated concatenation, no char-only or FastText-only baseline was built, and the final evaluation is `scripts/run_final_master_evaluation.py`. See the README and `docs/METHODOLOGY.md` for what was run.

---

## EXECUTIVE SUMMARY

**STATUS: PRODUCTION-READY FOR TRAINING**

The dataset has been successfully constructed, preprocessed, and validated per the split-v2 design. All critical quality checks pass. Data is ready for model development.

---

## 1. SPLIT VOLUMES & CLASS BALANCE

| Split | Malicious | Benign | Total | Role |
|-------|-----------|--------|-------|------|
| **Train** | 629,947 | 629,852 | 1,259,799 | Gradient updates (96.6% of data) |
| **Val-Unseen** | 11,999 | 11,999 | 23,998 | Early stopping & model selection (1.8%) |
| **Test-Unseen** | 10,000 | 9,998 | 19,998 | One-shot final eval (1.5%) [FROZEN] |

**Class Balance:** Perfect 1:1 DGA:benign ratio in all splits (ratio ≈ 1.0002) ✓

---

## 2. WORDLIST vs NON-WORDLIST DISTRIBUTION

### Training Set (32 families)
- **Non-Wordlist:** 509,947 DGA samples (26 families, 81.0% of DGA rows)
- **Wordlist:** 120,000 DGA samples (6 families, 19.0% of DGA rows; 9.5% of all train rows)
- **⚠️ KNOWN IMBALANCE:** Family-count disparity (26 non-WL vs 6 WL) creates 80/20 volume ratio
  - **MITIGATION:** Section 6 of Master Plan specifies stratified batch sampler targeting ~1:1 wordlist/non-wordlist per batch (Phase 3 implementation; as implemented the weights are 6.0 / 5.2, giving ≈39% / ≈35% wordlist rows per sampled batch, see `docs/METHODOLOGY.md` §4)

### Validation Set (6 families)
- Non-Wordlist: 6,000 (50.0%) — 3 families
- Wordlist: 5,999 (50.0%) — 3 families (balanced for model selection)

### Test Set (5 families) [NEVER PEEKED]
- Non-Wordlist: 4,000 (40.0%) — 2 families  
- Wordlist: 6,000 (60.0%) — 3 families (emphasis on wordlist generalization)

---

## 3. DOMAIN LENGTH ANALYSIS (SLD only, TLD-stripped)

| Split | Mean | Median | Std Dev | Min | Max |
|-------|------|--------|---------|-----|-----|
| Train | 12.07 | 11.0 | 5.35 | 2 | 63 |
| Val-Unseen | 12.50 | 11.0 | 6.32 | 2 | 60 |
| Test-Unseen | 13.28 | 12.0 | 6.37 | 2 | 60 |

**Observations:**
- Distributions are comparable across splits
- Slightly longer test-unseen domains (by design, reflects harder wordlist cases)
- Variance allows model to learn robust length-agnostic features

---

## 4. DATA QUALITY & PREPROCESSING CHECKS

| Check | Train | Val | Test | Status |
|-------|-------|-----|------|--------|
| Empty SLD strings | 0 | 0 | 0 | ✓ |
| SLD length < 1 char | 0 | 0 | 0 | ✓ |
| Non-ASCII entries | 0 | 0 | 0 | ✓ |
| Missing values | 1 | 0 | 0 | ✓ (1 NaN in the `sld` column: the legitimate domain `nan.co.jp`, whose SLD "nan" pandas parses as missing; non-critical) |

**Preprocessing Retention:** 99.99%+
- Raw → Processed: 1,303,894 → 1,303,795 rows (-99 rows = -0.007%)
- Only 99 single-character SLDs were dropped (no empty, non-ASCII or oversized entries; `eda/02_preprocessing.ipynb`)

---

## 5. CHARACTER VOCABULARY (Built from Train-Only)

- **Total tokens:** 42 (4 special + 38 regular)
- **Special tokens:** `<PAD>=0`, `<UNK>=1`, `<SOS>=2`, `<EOS>=3`
- **Regular chars:** `-`, `0-9`, `_`, `a-z` (full domain name alphabet)
- **OOV Rate:** 0 in train and test; val has 3 out-of-vocabulary characters (`'`, `)`, `|`) in 2 `manuelita` rows (recomputed on `data/processed/val_unseen.csv`; the original text said 0 in every split, and `evaluate_data_readiness.py` only printed its last split)
  - Train: 0 OOV characters
  - Val: 3 distinct OOV characters, 2 rows
  - Test: 0 OOV characters

**Implications:** Branch A (char-level Bi-LSTM) needs the `<UNK>` fallback only for those 2 val rows.

---

## 6. CROSS-SPLIT DEDUPLICATION (Leakage Check)

**Exact-domain deduplication applied:**

| Family | Split | Domains Removed | Reason (as originally written; `dedup_log.json` records counts only) |
|--------|-------|-----------------|--------|
| pykspa_noise | train | 499 | not recorded (`pykspa_noise` is UMUDGA-only, so not a UMUDGA/HF overlap) |
| suppobox | val_unseen | 1 | UMUDGA + HF intersection |
| pizd | test_unseen | 9 | Incomplete family overlap dedup |

**Result:** **Zero cross-split exact-domain matches** ✓
- Despite pizd having 100% overlap in source repositories (UMUDGA & HF both contain identical domains)
- Removed during Phase 1 preprocessing before split assignment
- This is an exact-domain (full FQDN) check only. At the second-level-domain (SLD) level the shipped CSVs do overlap: 1,311 val-unseen and 974 test-unseen SLDs also occur in train, and 73 SLDs occur in both val-unseen and test-unseen (counted on `data/processed/*.csv`; mostly benign rows).

---

## 7. FAMILY-LEVEL DISTRIBUTION

### Training Families (32 total: 26 non-WL + 6 WL)
- Most families: ~20,000 samples each (per cap)
- Exceptions:
  - `ccleaner`: 10,000 (smaller source pool)
  - `pykspa`: 19,947 (its source pool has 19,947 unique domains, below the cap; the 499 dedup removals are logged under `pykspa_noise`)
- Wordlist families: gozi, rovnix, nymaim, banjori, charbot, deception

### Validation Families (6 total)
- All at/near 2,000 samples (val cap)
- Non-WL: zeus-newgoz, ranbyus, kraken
- Wordlist: suppobox, bigviktor, manuelita (known hard-case family)

### Test Families (5 total) [BENCHMARK SPLIT]
- All at 2,000 samples (test cap)
- Non-WL: tinba, murofet
- Wordlist: matsnu, ngioweb, pizd

**Benchmark Alignment:**
- **ngioweb & pizd:** two of the three families Leyva La O (2025, under review) held out (the third, `bigviktor`, is a validation family here); recall vs their F1 and different training sets, so only contextually comparable
- **matsnu:** Supplementary harder case (was in Leyva's training, not held out — lower expected performance)

---

## 8. VOCABULARY & PREPROCESSING IMPACT

| Metric | Raw | Processed | Delta |
|--------|-----|-----------|-------|
| **Train** | — | — | — |
| Rows | 1,259,894 | 1,259,799 | -95 (-0.01%) |
| FQDN length (mean) | 16.5 | 12.1 | -4.4 |
| Entropy (mean) | 3.41 | 2.99 | -0.42 |
| **Val-Unseen** | — | — | — |
| Rows | 24,000 | 23,998 | -2 (-0.01%) |
| FQDN length (mean) | 17.7 | 12.5 | -5.2 |
| Entropy (mean) | 3.45 | 2.95 | -0.50 |
| **Test-Unseen** | — | — | — |
| Rows | 20,000 | 19,998 | -2 (-0.01%) |
| FQDN length (mean) | 17.6 | 13.3 | -4.4 |
| Entropy (mean) | 3.43 | 3.05 | -0.38 |

**Key Finding:** TLD stripping removes ~4-5 characters per domain while preserving lexical entropy signal — perfect for Branch B word segmentation without spurious `.com` / `.net` shortcuts.

---

## 9. WORDLIST FAMILY SUPPLY CHECK

All families meet minimum sample requirements:

| Family | Pool Size | Split | Cap | Status |
|--------|-----------|-------|-----|--------|
| charbot | 29,971 | train | 20,000 | ✓ |
| deception | 49,647 | train | 20,000 | ✓ |
| gozi | 260,262 | train | 20,000 | ✓ |
| rovnix | 1,003,728 | train | 20,000 | ✓ |
| nymaim | 1,011,640 | train | 20,000 | ✓ |
| banjori | 501,288 | train | 20,000 | ✓ |
| **bigviktor** | **2,000** | **val** | **1,500-2k** | **✓** |
| **ngioweb** | **2,000** | **test** | **1,500-2k** | **✓** |
| **pizd** | **9,559** | **test** | **1,500-2k** | **✓ Bonus** |
| **manuelita** | **29,969** | **val** | **1,500-2k** | **✓ Generous** |
| suppobox | 119,478 | val | 1,500-2k | ✓ Generous |

**Note:** bigviktor & ngioweb are at minimum (2,000), but sufficient per protocol.

---

## 10. BENCHMARK ANCHORS & EVALUATION PROTOCOL

**Performance Targets:**

| Benchmark | Source | Value | Protocol |
|-----------|--------|-------|----------|
| **Floor** | Drichel et al. (2022) | 19.4% F1 | Leave-one-group-out macro-F1 |
| **Ceiling** | Leyva La O (2025, under review) | 80.9–84.6% F1 | Held-out bigviktor/ngioweb/pizd (per `docs/LITERATURE_REVIEW.md`) |

**Your Test-Unseen Split Alignment:**
1. **ngioweb + pizd:** two of Leyva's three held-out families (`bigviktor` is validation here) → contextual comparison only (recall vs F1)
2. **matsnu:** Bonus harder case (they trained on it; you don't) → expect lower F1, demonstrates robustness
3. **tinba + murofet:** Non-wordlist baselines

**Checkpoint Strategy (Phase 4):**
- **Primary metric (as planned; the runs used macro-*recall*):** Macro-F1 on **val-unseen wordlist families only** (suppobox, bigviktor, manuelita)
- **Guardrail metric (as planned; only v3 enforces a 0.60 non-wordlist recall floor):** Non-wordlist val-unseen F1 (alert if significantly below baseline)
- Never optimize test-unseen (evaluate once, at the very end)

---

## 11. CRITICAL READINESS CHECKLIST

| Item | Status | Notes |
|------|--------|-------|
| Splits frozen (no cross-split contamination) | ✓ | 0 exact-domain matches |
| Class balance 1:1 in all splits | ✓ | Ratio ~1.0002 across the board |
| Vocabulary built from train-only | ✓ | 42 tokens (4 special + 38 regular) |
| OOV characters | ⚠️ | 0 in train and test; 3 characters in 2 val `manuelita` rows |
| Test-unseen kept out of training and model selection | ✓ | Marked frozen. Descriptive EDA (counts, lengths, per-family entropy, retention) was computed on all splits including test (`eda/01_eda_raw.ipynb`, `eda/03_eda_after_and_comparison.ipynb`), so it was not "not peeked" in that sense |
| Wordlist/non-wordlist families properly split | ✓ | 6 WL in train; 3 each in val/test |
| Version-grouped families kept together | ✓ | fobber/kraken/murofet/ranbyus/vawtrak/gozi/suppobox |
| Benign 1:1 matched per split | ✓ | Top-1M style source (documented limitation) |
| Min sample caps met for val/test | ✓ | All families >= 1,500–2,000 |
| **ATTENTION:** Family-count imbalance (80/20 non-WL bias) | ⚠️ | Requires stratified sampling (Phase 3) |
| Benign source documented as limitation | ✓ | Top-1M style (easy mode critique noted) |

---

## 12. ARCHITECTURE READINESS

### Branch A: Character-Level Bi-LSTM
- **Input:** SLD as sequence of integers (vocab indices 0-41)
- **Vocab:** 42 tokens, 0 OOV in train and test (3 chars in 2 val rows)
- **Sequence lengths:** mean 12.07, range 2-63
- **Ready:** Embed + BiLSTM architecture can begin immediately

### Branch B: Word-Level with Frozen FastText
- **Input:** SLD after wordninja DP segmentation
- **Example:** "reindeerhorse" → ["reindeer", "horse"] → FastText vectors
- **Embeddings:** Pretrained `.bin` format (subword n-gram fallback for segmentation errors/rare tokens)
- **Status:** Ready for wordninja integration + pretrained FastText download (Phase 3)
- **Key:** DP segmentation must run on **preprocessed SLDs only** (Train-only vocab consistency)

### Dual-Branch Fusion
- **Layer:** Concatenate Branch A final state + Branch B aggregated embeddings
- **Classification:** Dense layers → binary (DGA/Benign)
- **Training:** Stratified batch sampler (Section 6) targeting ~1:1 WL:non-WL per batch

---

## 13. TRAINING READINESS

**What's ready NOW (Phase 2 can start immediately):**
1. ✓ Raw data loaded (UMUDGA + HF)
2. ✓ Splits frozen (train/val/test) with no leakage
3. ✓ Preprocessing complete (lowercase, TLD-strip, dedup, non-ASCII drop, length filter)
4. ✓ Character vocabulary built (38 regular chars, 42 total tokens)
5. ✓ Benign balanced 1:1 per split
6. ✓ EDA completed (29 figures, per-family stats, before/after comparison)

**What must be implemented in Phase 2-3:**
1. Wordninja DP segmentation pipeline
2. Pretrained FastText loader (`.bin` format, frozen)
3. Stratified batch sampler (wordlist/non-wordlist ratio tuning)
4. Bi-LSTM + Dense encoder (Branch A)
5. Dual-branch fusion + binary classifier
6. Training loop with val-unseen checkpoint selection (primary: wordlist F1 macro)
7. ModernBERT baseline (on Kaggle, 12-hour session, parallel to Branch A/B)

**Phase 5 (final evaluation):**
- Load frozen test-unseen (first and only look)
- Report per-family F1/precision/recall
- Compare to Drichel floor (19.4%) and Leyva ceiling (80.9–84.6%)

---

## 14. KEY INSIGHTS & RECOMMENDATIONS

1. **Data Integrity:** 99.99%+ retention; preprocessing is minimal, high-quality
2. **Balance:** Perfect 1:1 DGA:benign; wordlist underrepresented (19% of train DGA rows) by family count, not by design issue — requires stratified sampling
3. **Evaluation Protocol:** Your test-unseen ngioweb/pizd overlap with the cited study's held-out families; the 80.9–84.6% ceiling is F1 on a different protocol, so only a contextual comparison
4. **Hard Cases:** manuelita (known hard family) in val-unseen gives visibility during tuning; matsnu as bonus
5. **Benchmarking:** Clear floor (19.4%) and ceiling (80.9–84.6%); target: beat floor meaningfully, aim to match ceiling

---

## 15. NEXT IMMEDIATE STEPS

1. **Phase 2A:** Implement wordninja DP segmentation + verify on sample SLDs
2. **Phase 2B:** Download pretrained FastText `.bin` (`cc.en.300.bin`), test FastText-only baseline (planned; never built)
3. **Phase 3:** Implement stratified batch sampler (target 1:1 WL:non-WL)
4. **Phase 3:** Dual-branch architecture + training loop
5. **Parallel:** Kick off ModernBERT fine-tuning on Kaggle (time-sensitive)
6. **Phase 4:** Hyperparameter tuning (Primary: val-unseen wordlist macro-F1; Guardrail: non-WL val F1)
7. **Phase 5:** One-shot test-unseen evaluation (FROZEN — do not iterate after this)

---

**Evaluation Date:** 2026-08-29  
**Dataset Version:** LFO v2 (rebalanced for hard-case visibility + benchmark validity)  
**Status:** ✅ READY FOR TRAINING
