# Datasets — Provenance, Merge Rules & Audit

The benchmark corpus is 1,303,795 labeled domains (43 DGA families + benign), constructed from three public sources, merged at the family level, deduplicated at the domain-string level, and partitioned with the Leave-Families-Out protocol described in [`METHODOLOGY.md`](METHODOLOGY.md).

---

## 1. Sources

### UMUDGA — Zago, Gil Pérez & Martínez Pérez (2020)
- **What:** 50 malware DGA family folders + benign/legit class; 30M+ labeled domains.
- **Where:** Mendeley Data, DOI [10.17632/y8ph45msv8.1](https://doi.org/10.17632/y8ph45msv8.1); companion papers in *Data in Brief* 30:105400 and *Computers & Security* 92:101719.
- **Supplies:** 38 of the 43 families (all but the five Hugging Face-only families below, per `data/reports/pool_inventory.json`): all 26 non-wordlist training families, the non-wordlist validation/test families (`kraken`, `ranbyus`, `zeus-newgoz`, `tinba`, `murofet`), and 7 wordlist/wordlist-adjacent families (`gozi`, `rovnix`, `nymaim`, `pizd`, `banjori`, `matsnu`, `suppobox`). `ccleaner` and `pykspa_noise` come from UMUDGA only.
- **Known property (stated in limitations):** domains are generated deterministically by running each family's DGA in a controlled environment with fixed parameters (per the UMUDGA data descriptor) — realistic strings, not live sinkhole captures.

### Reynier/moe-wordlist-dga-models — Leyva La O, Catania & Gonzalez (2025, under review)
- **What:** the dataset release accompanying *Expert Selection for Wordlist-Based DGA Detection* (the model card says "under review"; no published venue could be verified), on [Hugging Face](https://huggingface.co/datasets/Reynier/moe-wordlist-dga-models).
- **Supplies:** the 5 wordlist families absent from UMUDGA (`charbot`, `deception`, `manuelita`, `bigviktor`, `ngioweb`).
- **Note:** the two sources overlap on some families (e.g. `matsnu` 133,456, `pizd` 9,559, `nymaim` 225,801 shared domains per `pool_inventory.json`), which is why deduplication operates on domain strings, not family names (§3).

### Benign — UMUDGA `legit` list
- `build_dataset.py` samples benign domains from the largest file in UMUDGA's `legit/list/` (a ~1M-domain top-sites list; UMUDGA's own descriptor attributes it to Alexa, which was not re-checked here) 1:1 per split. No Tranco source appears in the code; earlier text naming Alexa/Tranco is not supported by the pipeline.
- **Known property (stated in limitations):** top-sites benign traffic is structurally "easy mode" relative to adversarial negatives.

## 2. Family classification (wordlist vs non-wordlist)

Wordlist status follows the UMUDGA paper's own † markings (`gozi`, `matsnu`, `rovnix`, `suppobox` confirmed) plus its collision analysis (`nymaim`, `pizd` wordlist-adjacent), with `banjori` counted as wordlist and kept in training only (its wordlist status was not independently verified here; some sources list it as dictionary-based). `charbot`, `deception`, `manuelita`, `bigviktor`, `ngioweb` are wordlist per Leyva La O et al. (2025, under review).

## 3. Merge & dedup rules

1. **Family-level union** of the two DGA sources; multi-variant families collapse to one label before split assignment (`gozi_gpl/luther/nasa/rfc4343 → gozi`, `fobber_v1/v2 → fobber`, `suppobox_1/2/3 → suppobox`, `murofet_v1/2/3 → murofet`, `kraken_v1/v2 → kraken`, `ranbyus_v1/v2 → ranbyus`, `vawtrak_v1/2/3 → vawtrak`) — so no variant of a family can straddle splits.
2. **Domain-string deduplication** (exact FQDN, lowercased) — necessary because the sources overlap (e.g., `pizd` has ~100% string overlap between UMUDGA and the HF release). During construction, cross-split exact matches were removed, 509 in total (`pykspa_noise` 499, `suppobox` 1, `pizd` 9; `data/reports/dedup_log.json`, which does not record the reason) — i.e., **zero cross-split contamination of full domain strings in the frozen splits**. This holds at the full-domain level only: after TLD stripping, 1,311 val-unseen and 974 test-unseen second-level domains (SLDs) also occur in the train split, and 73 SLDs occur in both val-unseen and test-unseen (counted on `data/processed/*.csv`). By row, the train overlap is 2,128 val rows (1,543 benign, 508 `kraken`, 74 `manuelita`, 3 `suppobox`) and 1,248 test rows (1,246 benign, 2 `pizd`); the val/test overlap is 349 val rows and 328 test rows, 99% benign.
3. **Per-family caps:** train ≤ 20,000/family; val/test 2,000/family; benign 1:1 matched per split.
4. **Preprocessing:** `tldextract` SLD isolation → lowercase → FQDN dedup → non-ASCII drop → drop empty, single-character and >100-character SLDs (99 single-character rows removed; resulting SLD length 2–63). Retention 99.99% (1,303,894 → 1,303,795). Note: `build_dataset.py` as committed additionally drops cross-split duplicate SLDs (keeping train > val > test), but the shipped CSVs keep them (`eda/02_preprocessing.ipynb` states they are retained, "otherwise we'd lose 27k rows"); which script version produced the shipped CSVs is not recorded.

## 4. Split volumes (final, audited)

| Split | DGA | Benign | Total | Families |
|---|---:|---:|---:|---|
| Train | 629,947 | 629,852 | 1,259,799 | 32 (26 non-WL + 6 WL) |
| Val-Unseen | 11,999 | 11,999 | 23,998 | 6 held-out (3 WL + 3 non-WL) |
| Test-Unseen | 10,000 | 9,998 | 19,998 | 5 zero-day (3 WL + 2 non-WL) — frozen |

Supply checks and per-family volumes: [`DATA_READINESS_EVALUATION.md`](../DATA_READINESS_EVALUATION.md).

## 5. Quality audit (pre-training, automated)

Run by `evaluate_data_readiness.py`; full report in [`DATA_READINESS_EVALUATION.md`](../DATA_READINESS_EVALUATION.md):

- Class balance ≈ 1:1 in every split (ratio ≈ 1.0002).
- Character vocabulary: 42 tokens (4 special + 38 regular), built **train-only**; 0 OOV characters in train and test, 3 (`'`, `)`, `|`) in 2 val `manuelita` rows.
- 0 empty/non-ASCII SLDs; 99.99% preprocessing retention.
- Domain length (SLD): train mean 12.07 (σ 5.35), test mean 13.28 — comparable across splits.

## 6. Accessing / rebuilding

- **Merged corpus (as used):** [`kaggle.com/datasets/walidmahmood/dga-merged-umudga-rhena`](https://www.kaggle.com/datasets/walidmahmood/dga-merged-umudga-rhena) — `data/processed/{train.csv, val_unseen.csv, test_unseen.csv}` + `char_vocab.json`; the executed notebooks mounted it as `walidmahmood/dga-umudga-rhena-merged`, and neither slug was checked online.
- **Rebuild from sources:** download UMUDGA (Mendeley DOI above) and the HF release, then run `build_dataset.py` from the repo root with the `DGA_DATA_ROOT` environment variable pointing at the folder containing both source folders. The script emits raw + processed splits, the split audit, and the train-only vocab. Verify with `evaluate_data_readiness.py`.

## 7. Licensing & attribution

This repository ships **code, splits metadata, and evaluation artifacts only** — not the datasets themselves. If you use the merged corpus, you must also cite the three sources above (UMUDGA per its DOI, including its `legit` list; the Leyva La O et al. manuscript/model card for the HF release). Dataset licensing follows the original sources.
