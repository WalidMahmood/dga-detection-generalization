#!/usr/bin/env python3
"""
95% bootstrap intervals for the threshold metrics, from committed per-family results.

Resampling is stratified by family. For any metric that depends only on which domains
were classified correctly, resampling a family's n domains with replacement is the same
as drawing its correct count from Binomial(n, observed recall), so no per-sample scores
are needed. ROC-AUC and PR-AUC do need per-sample scores and are not computed here.

The intervals describe test-set sampling noise only. Every model is one training run,
so they say nothing about how much a re-trained model would differ.

Run from the repository root:  python scripts/bootstrap_ci.py
Writes reports/metrics/bootstrap_ci.json. Needs numpy only.
"""
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "reports" / "metrics" / "bootstrap_ci.json"
N_RESAMPLES = 10_000
SEED = 42

TEST_N = {"ngioweb": 2000, "pizd": 2000, "matsnu": 2000, "tinba": 2000, "murofet": 2000, "legit": 9998}
VAL_N = {"suppobox": 2000, "bigviktor": 2000, "manuelita": 1999, "legit": 11999}
ABLATION = "v3 + coherence (ablation)"


def resample(recall: dict, sizes: dict, rng) -> dict:
    """N_RESAMPLES draws of each family's recall."""
    return {f: rng.binomial(n, round(recall[f] * n) / n, N_RESAMPLES) / n for f, n in sizes.items()}


def interval(point: float, draws) -> dict:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def test_metrics(recall: dict, rng) -> dict:
    d = resample(recall, TEST_N, rng)
    r = {f: round(recall[f] * n) / n for f, n in TEST_N.items()}

    def f1(x):
        tp = sum(x[f] * TEST_N[f] for f in TEST_N if f != "legit")
        fp = (1 - x["legit"]) * TEST_N["legit"]
        fn = sum(TEST_N[f] for f in TEST_N if f != "legit") - tp
        return 2 * tp / (2 * tp + fp + fn)

    out = {f: interval(r[f], d[f]) for f in TEST_N if f != "legit"}
    for name, fams in (("wl_macro", ("ngioweb", "pizd", "matsnu")),
                       ("zero_shot_wl", ("ngioweb", "pizd")),
                       ("non_wl_macro", ("tinba", "murofet"))):
        out[name] = interval(np.mean([r[f] for f in fams]), np.mean([d[f] for f in fams], axis=0))
    out["benign_fpr"] = interval(1 - r["legit"], 1 - d["legit"])
    out["f1"] = interval(f1(r), f1(d))
    return out


def val_metrics(recall: dict, rng) -> dict:
    d = resample(recall, VAL_N, rng)
    r = {f: round(recall[f] * n) / n for f, n in VAL_N.items()}
    wl = ("suppobox", "bigviktor", "manuelita")
    return {"wl_macro": interval(np.mean([r[f] for f in wl]), np.mean([d[f] for f in wl], axis=0)),
            "benign_fpr": interval(1 - r["legit"], 1 - d["legit"])}


def v3_val_recall() -> dict:
    """v3's per-family validation recall as printed (3 dp) by its executed notebook."""
    nb = json.loads((REPO / "training" / "03_dual_branch_v3.ipynb").read_text(encoding="utf-8"))
    text = "".join("".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs", []))
    found = dict(re.findall(r"^(\w+)\s+n=\d+ wordlist=\w+ recall/acc ([\d.]+)", text, re.M))
    return {f: float(found[f]) for f in VAL_N}


def main() -> None:
    rng = np.random.default_rng(SEED)
    main_metrics = json.loads((REPO / "reports" / "metrics" / "complete_evaluation_metrics.json")
                              .read_text(encoding="utf-8"))
    abl = json.loads((REPO / "training" / "results" / "ablation_metrics.json").read_text(encoding="utf-8"))

    test = {name: test_metrics(recall, rng) for name, recall in main_metrics["per_family_breakdown"].items()}
    test[ABLATION] = test_metrics(abl["test"]["per_family_recall"], rng)
    val = {"Dual-Branch (v3)": val_metrics(v3_val_recall(), rng),
           ABLATION: val_metrics(abl["val"]["per_family_recall"], rng)}

    # Ablation recall at matched benign FPR. The threshold is held fixed, so these intervals do
    # not include the uncertainty of choosing it.
    matched = {row["target"]: {f: interval(row[f], rng.binomial(TEST_N[f], row[f], N_RESAMPLES) / TEST_N[f])
                               for f in ("ngioweb", "pizd", "matsnu")}
               for row in abl["matched_fpr_test_threshold_from_test"]}

    OUT.write_text(json.dumps({
        "method": "percentile bootstrap, stratified by family, drawn as binomial counts",
        "note": "test-set sampling noise only; one training run per model",
        "n_resamples": N_RESAMPLES, "seed": SEED, "test": test, "val": val,
        "matched_fpr_ablation": matched,
    }, indent=2) + "\n", encoding="utf-8")

    cols = ["ngioweb", "pizd", "matsnu", "tinba", "murofet", "wl_macro", "zero_shot_wl", "non_wl_macro", "benign_fpr", "f1"]
    for split, table in (("test", test), ("val", val)):
        for name, m in table.items():
            print(split, f"{name:28s}", " ".join(f"{c}={m[c]['point']*100:.2f}[{m[c]['lo']*100:.1f},{m[c]['hi']*100:.1f}]"
                                               for c in cols if c in m))


if __name__ == "__main__":
    main()
