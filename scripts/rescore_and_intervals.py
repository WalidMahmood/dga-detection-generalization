#!/usr/bin/env python3
"""
Re-score the saved weights and add the intervals that need per-domain scores:
ROC-AUC, PR-AUC, and recall at matched benign false-positive rates.

The model and feature code is taken from scripts/run_final_master_evaluation.py (the
script that wrote the committed test tables): its function and class definitions are
executed as they are, so this file holds no second copy of the models.

Two checks run first, and the script stops if either fails:
  1. v3's validation wordlist macro recall from its saved weights is 0.3892 (computed on CPU,
     which matches the training run exactly; a different GPU can move a borderline domain).
  2. Every system reproduces the committed test table (per-family recall within 0.001,
     ROC-AUC and PR-AUC within 0.0005).

Intervals are percentile bootstraps stratified by family, on test and on validation
(each with its own benign false-positive rates). Every system sees the same
resamples, so differences between two systems are paired. For matched-rate recall the
threshold is chosen again inside each resample. They describe test-set sampling noise
only; every model is one training run.

Needs torch, transformers, gensim, wordninja, scikit-learn, xgboost and the local
weights in training/weights/ (not in git).

Run from the repository root:  python scripts/rescore_and_intervals.py
Writes reports/metrics/score_intervals.json and, not for git,
training/results/rescored_{val,test}_scores.csv.
"""
import argparse
import ast
import gc
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

N_RESAMPLES = 10_000
SEED = 42
V3_VAL_WL = 0.3892
TEST_WL = ("ngioweb", "pizd", "matsnu")
VAL_WL = ("suppobox", "bigviktor", "manuelita")
ABLATION = "v3 + coherence (ablation)"
V3, COH, BERT = "Dual-Branch (v3)", "Dual-Branch Coherent", "ModernBERT-Base"
PAIRS = ((COH, BERT), (V3, BERT), (COH, V3), (ABLATION, V3), (ABLATION, COH), (ABLATION, BERT))
DEFS = ("shannon_entropy", "ngram_common", "extract_lexical_features", "segment_domain",
        "compute_coherence_features", "encode_chars", "DualBranchInferenceDataset", "collate_dual",
        "WordBranch", "DualBranchPerfect", "DualBranchCoherent")


def load_definitions(script: Path, namespace: dict) -> None:
    """Execute only the named top-level functions and classes of the evaluation script."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in DEFS]
    missing = set(DEFS) - {n.name for n in nodes}
    if missing:
        raise SystemExit(f"evaluation script no longer defines: {sorted(missing)}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(script), "exec"), namespace)


def score_all(repo: Path, splits: dict, vectors_cache: Path | None) -> dict:
    """Probabilities of the seven systems for every split: {split: {system: array}}."""
    import joblib
    import torch
    import wordninja
    from torch.nn.utils.rnn import pack_padded_sequence
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    weights = repo / "training" / "weights"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads((repo / "data" / "vocab" / "char_vocab.json").read_text(encoding="utf-8"))
    ns = dict(np=np, torch=torch, nn=torch.nn, math=math, Counter=Counter, wordninja=wordninja,
              Dataset=Dataset, pack_padded_sequence=pack_padded_sequence, char2idx=vocab["vocab"])
    load_definitions(repo / "scripts" / "run_final_master_evaluation.py", ns)

    slds = {k: df["sld"].fillna("").astype(str).values for k, df in splits.items()}
    tokens = sorted({w for s in slds.values() for x in s for w in ns["segment_domain"](x)})
    if vectors_cache and vectors_cache.exists():
        z = np.load(vectors_cache, allow_pickle=True)
        matrix = z["V"]  # read once: every z["V"] access loads the whole array again
        table = {t: matrix[i] for i, t in enumerate(z["tokens"].tolist())}
        lost = [t for t in tokens if t not in table]
        if lost:
            raise SystemExit(f"vector cache lacks {len(lost)} tokens, e.g. {lost[:5]}")
        print(f"word vectors: {len(tokens):,} tokens from {vectors_cache}")
    else:
        from gensim.models.fasttext import load_facebook_model
        t0 = time.time()
        ft = load_facebook_model(str(weights / "cc.en.300.bin"))
        table = {t: np.array(ft.wv[t.lower()] if t.lower() in ft.wv else np.zeros(300), dtype=np.float32)
                 for t in tokens}
        del ft
        gc.collect()
        print(f"word vectors: {len(tokens):,} tokens from cc.en.300.bin in {time.time() - t0:.0f}s")
    ns["get_word_vector"] = lambda w: table[w]

    out = {k: {} for k in splits}

    for name, file in (("Random Forest", "rf_best.pkl"), ("XGBoost", "xgb_best.pkl")):
        obj = joblib.load(weights / file)
        model = obj["model"] if isinstance(obj, dict) else obj
        for k in splits:
            out[k][name] = model.predict_proba(ns["extract_lexical_features"](slds[k]))[:, 1]
        print("scored", name)

    loaders = {}
    for k in splits:
        cols = ([], [], [], [], [])
        for s in slds[k]:
            ids, n = ns["encode_chars"](s)
            words = ns["segment_domain"](s)
            for col, item in zip(cols, (ids, n, np.stack([table[w] for w in words]), len(words),
                                        ns["compute_coherence_features"](words, n, s))):
                col.append(item)
        loaders[k] = DataLoader(ns["DualBranchInferenceDataset"](*cols), batch_size=256,
                                shuffle=False, collate_fn=ns["collate_dual"])

    for name, cls, file, n_inputs in ((V3, "DualBranchPerfect", "dual_branch_best.pt", 4),
                                      (COH, "DualBranchCoherent", "dual_branch_coherent_best.pt", 5)):
        model = ns[cls](vocab_size=vocab["size"]).to(device)
        model.load_state_dict(torch.load(weights / file, map_location=device))
        model.eval()
        for k in splits:
            probs = []
            with torch.no_grad():
                for batch in loaders[k]:
                    inputs = [t.to(device) for t in batch[:n_inputs]]
                    probs.append(torch.sigmoid(model(*inputs)).cpu().numpy())
            out[k][name] = np.concatenate(probs)
        print("scored", name)
        if name == V3:  # check 1 is made on CPU, see run_checks
            model.cpu()
            with torch.no_grad():
                v3_val_cpu = np.concatenate([torch.sigmoid(model(*batch[:n_inputs])).numpy()
                                             for batch in loaders["val"]])
            print("scored", name, "validation on CPU")

    path =weights / "modernbertweights" / "training_weights" / "modernbert_best"
    tok = AutoTokenizer.from_pretrained(path)
    bert = AutoModelForSequenceClassification.from_pretrained(path).float().to(device).eval()
    for k in splits:
        probs = []
        with torch.no_grad():
            for i in range(0, len(slds[k]), 128):
                enc = tok([str(s) for s in slds[k][i:i + 128]], truncation=True, max_length=32,
                          padding=True, return_tensors="pt").to(device)
                probs.append(torch.softmax(bert(**enc).logits, dim=1)[:, 1].cpu().numpy())
        out[k][BERT] = np.concatenate(probs)
    print("scored", BERT)

    for k in splits:
        out[k]["Ensemble (BERT + Dual v3)"] = 0.5 * out[k][BERT] + 0.5 * out[k][V3]
        out[k]["Ensemble (BERT + Dual Coh)"] = 0.5 * out[k][BERT] + 0.5 * out[k][COH]
    return out, v3_val_cpu


def recall_at(scores, families, threshold, strict=False) -> dict:
    """Per-family recall (benign: accuracy) at one threshold."""
    pred = scores > threshold if strict else scores >= threshold
    return {f: float((pred[families == f] == (f != "legit")).mean()) for f in np.unique(families)}


def run_checks(repo: Path, splits: dict, probs: dict, v3_val_cpu: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    val, test = splits["val"], splits["test"]

    def v3_wordlist_macro(p):
        r = recall_at(p, val["family"].values, 0.5, strict=True)
        return float(np.mean([r[f] for f in VAL_WL]))

    # The committed 0.3892 was computed on Kaggle's GPU and is matched exactly on CPU. Another
    # GPU can move a domain that sits on the 0.50 boundary, so both values are reported.
    v3_wl = v3_wordlist_macro(v3_val_cpu)
    v3_wl_device = v3_wordlist_macro(probs["val"][V3])
    flipped = [{"sld": str(val["sld"].iloc[i]), "family": str(val["family"].iloc[i]),
                "p_cpu": float(v3_val_cpu[i]), "p_device": float(probs["val"][V3][i])}
               for i in np.flatnonzero((v3_val_cpu > 0.5) != (probs["val"][V3] > 0.5))]
    others = {}
    for name in (COH, BERT):
        r = recall_at(probs["val"][name], val["family"].values, 0.5, strict=True)
        others[name] = float(np.mean([r[f] for f in VAL_WL]))
    print(f"\nCHECK 1  v3 validation wordlist macro = {v3_wl:.6f} on CPU (expected {V3_VAL_WL}); "
          f"{v3_wl_device:.6f} on the scoring device")
    print(f"         {len(flipped)} validation domain(s) cross 0.50 between the two: {flipped[:5]}")
    print("         also: "+ ", ".join(f"{k} {v:.4f}" for k, v in others.items()))

    committed = json.loads((repo / "reports" / "metrics" / "complete_evaluation_metrics.json")
                           .read_text(encoding="utf-8"))
    ranking = {r["Model"]: r for r in committed["detailed_metrics"]}
    y = test["label_binary"].values.astype(int)
    print("CHECK 2  committed test table: largest difference per system")
    table, bad = {}, []
    for name, want in committed["per_family_breakdown"].items():
        p = probs["test"][name]
        got = recall_at(p, test["family"].values, 0.5)
        d_fam = max(abs(got[f] - want[f]) for f in want)
        d_auc = abs(roc_auc_score(y, p) - ranking[name]["ROC-AUC"])
        d_ap = abs(average_precision_score(y, p) - ranking[name]["PR-AUC (AP)"])
        table[name] = {"family_recall": d_fam, "roc_auc": float(d_auc), "pr_auc": float(d_ap)}
        ok = d_fam <= 0.001 and d_auc <= 0.0005 and d_ap <= 0.0005
        print(f"         {name:28s} recall {d_fam:.5f}  ROC-AUC {d_auc:.6f}  PR-AUC {d_ap:.6f}"
              f"  {'ok' if ok else 'MISMATCH'}")
        if not ok:
            bad.append(name)
    if abs(v3_wl - V3_VAL_WL) >= 5e-5:
        raise SystemExit(f"STOP: check 1 failed, v3 validation wordlist macro is {v3_wl:.6f}")
    if bad:
        raise SystemExit(f"STOP: check 2 failed for {bad}")
    return {"v3_val_wordlist_macro_cpu": v3_wl, "v3_val_wordlist_macro_scoring_device": v3_wl_device,
            "v3_val_domains_crossing_0.5": flipped, "other_val_wordlist_macro": others,
            "test_table_max_diff": table}


def interval(point: float, draws) -> dict:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def bootstrap(split: pd.DataFrame, probs: dict, wordlist: tuple) -> dict:
    """Intervals for one split. Rates are matched to benign FPRs measured on that split."""
    y = split["label_binary"].values.astype(int)
    fam = split["family"].values
    n = len(y)
    rows = {f: np.flatnonzero(fam == f) for f in sorted(np.unique(fam))}
    names = list(probs)
    cols = (*wordlist, "wl_macro")

    ben = rows["legit"]
    targets = {f"{label}@0.5": float((probs[s][ben] >= 0.5).mean())
               for label, s in (("ModernBERT", BERT), ("Coherent", COH), ("v3", V3), ("ablation", ABLATION))}
    targets.update({"1%": 0.01, "5%": 0.05, "10%": 0.10})
    q = 1 - np.array(list(targets.values()))

    order, starts, scores = {}, {}, {}
    for s in names:
        scores[s] = np.asarray(probs[s], dtype=np.float64)
        order[s] = np.argsort(-scores[s], kind="stable")
        ordered = scores[s][order[s]]
        starts[s] = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])

    def ranking(s, weight):
        w = weight[order[s]]
        pos = w * y[order[s]]
        gp = np.add.reduceat(pos, starts[s])
        gn = np.add.reduceat(w - pos, starts[s])
        tp, fp = np.cumsum(gp), np.cumsum(gn)
        auc = np.dot(gn, tp - 0.5 * gp) / (tp[-1] * fp[-1])
        ap = np.dot(gp, tp / np.maximum(tp + fp, 1)) / tp[-1]
        return auc, ap

    def with_macro(recall):
        return np.concatenate([recall, recall.mean(axis=0, keepdims=True)])

    def matched(s, idx):
        thr = np.quantile(scores[s][idx["legit"]], q)
        rec = np.stack([(scores[s][idx[f]][None, :] > thr[:, None]).mean(axis=1) for f in wordlist])
        return thr, with_macro(rec)

    def fixed(s, idx):
        return with_macro(np.array([(scores[s][idx[f]] >= 0.5).mean() for f in wordlist]))

    point_rank = {s: ranking(s, np.ones(n)) for s in names}
    point_match = {s: matched(s, rows) for s in names}
    point_fixed = {s: fixed(s, rows) for s in names}

    d_rank = {s: np.empty((N_RESAMPLES, 2)) for s in names}
    d_match = {s: np.empty((N_RESAMPLES, len(cols), len(q))) for s in names}
    d_fixed = {s: np.empty((N_RESAMPLES, len(cols))) for s in names}
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    for b in range(N_RESAMPLES):
        idx = {f: r[rng.integers(0, len(r), len(r))] for f, r in rows.items()}
        weight = np.bincount(np.concatenate(list(idx.values())), minlength=n).astype(np.float64)
        for s in names:
            d_rank[s][b] = ranking(s, weight)
            d_match[s][b] = matched(s, idx)[1]
            d_fixed[s][b] = fixed(s, idx)
    print(f"bootstrap: {N_RESAMPLES:,} resamples, {len(names)} systems, {time.time() - t0:.0f}s")

    out = {"targets": targets, "ranking": {}, "matched_fpr": {}, "paired_differences": {}}
    for s in names:
        out["ranking"][s] = {m: interval(point_rank[s][i], d_rank[s][:, i])
                             for i, m in enumerate(("roc_auc", "pr_auc"))}
        thr = point_match[s][0]
        out["matched_fpr"][s] = {
            t: {"threshold": float(thr[j]), "achieved_fpr": float((scores[s][ben] > thr[j]).mean()),
                **{f: interval(point_match[s][1][i, j], d_match[s][:, i, j]) for i, f in enumerate(cols)}}
            for j, t in enumerate(targets)}

    for a, b in PAIRS:
        out["paired_differences"][f"{a} minus {b}"] = {
            "roc_auc": interval(point_rank[a][0] - point_rank[b][0], d_rank[a][:, 0] - d_rank[b][:, 0]),
            "pr_auc": interval(point_rank[a][1] - point_rank[b][1], d_rank[a][:, 1] - d_rank[b][:, 1]),
            "at_0.5": {f: interval(point_fixed[a][i] - point_fixed[b][i], d_fixed[a][:, i] - d_fixed[b][:, i])
                       for i, f in enumerate(cols)},
            "matched_fpr": {t: {f: interval(point_match[a][1][i, j] - point_match[b][1][i, j],
                                            d_match[a][:, i, j] - d_match[b][:, i, j])
                                for i, f in enumerate(cols)}
                            for j, t in enumerate(targets)}}
    return out


def val_chosen_thresholds(test: pd.DataFrame, probs: dict, val: pd.DataFrame, val_probs: dict,
                          targets: dict) -> dict:
    """Robustness: choose each threshold on validation benign scores, then apply it to test."""
    tben = test["family"].values == "legit"
    vben = val["family"].values == "legit"
    q = 1 - np.array(list(targets.values()))
    out = {}
    for s, p in probs.items():
        p = np.asarray(p, dtype=np.float64)
        thr = np.quantile(np.asarray(val_probs[s], dtype=np.float64)[vben], q)
        out[s] = {t: {"test_fpr": float((p[tben] > thr[j]).mean()),
                      **{f: float((p[test["family"].values == f] > thr[j]).mean()) for f in TEST_WL}}
                  for j, t in enumerate(targets)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--ablation-dir", type=Path, help="default: <repo>/training/results")
    ap.add_argument("--vectors-cache", type=Path,
                    help=".npz with 'tokens' and 'V' from gensim, used instead of loading the 7 GB model")
    args = ap.parse_args()
    repo = args.repo.resolve()
    ablation_dir = args.ablation_dir or repo / "training" / "results"

    data = repo / "data" / "processed"
    splits = {"val": pd.read_csv(data / "val_unseen.csv"),  # as the training notebooks read it
              "test": pd.read_csv(data / "test_unseen.csv", keep_default_na=False)}
    probs, v3_val_cpu = score_all(repo, splits, args.vectors_cache)
    checks = run_checks(repo, splits, probs, v3_val_cpu)

    for k, df in splits.items():
        saved = pd.read_csv(ablation_dir / f"ablation_{k}_scores.csv", keep_default_na=False)
        same = (len(saved) == len(df) and (saved["family"].values == df["family"].values).all()
                and (saved["label"].values == df["label_binary"].values).all())
        if not same:
            raise SystemExit(f"STOP: ablation {k} scores do not line up with the data file")
        probs[k][ABLATION] = saved["score"].values
        frame = df[["sld", "family", "label_binary"]].copy()
        for name, p in probs[k].items():
            frame[name] = p
        frame.to_csv(repo / "training" / "results" / f"rescored_{k}_scores.csv", index=False)

    result = {k: bootstrap(splits[k], probs[k], wl) for k, wl in (("test", TEST_WL), ("val", VAL_WL))}
    result["val_chosen_threshold_on_test"] = val_chosen_thresholds(
        splits["test"], probs["test"], splits["val"], probs["val"], result["test"]["targets"])
    out = repo / "reports" / "metrics" / "score_intervals.json"
    out.write_text(json.dumps({
        "method": "percentile bootstrap stratified by family, paired across systems; "
                  "matched-rate thresholds re-chosen in every resample",
        "note": "test-set sampling noise only; one training run per model",
        "n_resamples": N_RESAMPLES, "seed": SEED, "checks": checks, **result,
    }, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
