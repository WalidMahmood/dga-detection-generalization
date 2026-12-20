#!/usr/bin/env python3
"""
Verify that every number published in README.md is consistent with the
committed evaluation artifacts (reports/metrics/complete_evaluation_metrics.json)
and with the outputs stored in the executed notebooks under training/.

Checks:
  1. The three README result tables (master, per-family, diagnostics) against
     the metrics JSON, cell by cell.
  2. Every derived headline claim (+21.4% rel, +24.4% rel, 88.6%, the 6.0x
     parameter reduction, recall-per-million-parameter table, ensemble
     operating point).
  3. Internal consistency of the confusion counts (TP+FP+TN+FN == 19,998).
  4. Validation numbers (WL macro-recall at 0.5, and accuracy / F1 / ROC-AUC)
     in README section 5 (notebook map) and section 7, against the outputs
     printed by the executed notebooks and training/results/baselines/*.json;
     test columns against the metrics JSON.
  5. The one-change ablation (training/results/ablation_metrics.json) and the 95%
     intervals (reports/metrics/bootstrap_ci.json) as they appear in README.md,
     docs/FINDINGS.md and paper/paper.tex.

Run from the repository root:  python scripts/verify_results.py
Exits non-zero on any mismatch. No dataset, weights, or GPU required.
"""
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
METRICS = REPO / "reports" / "metrics" / "complete_evaluation_metrics.json"
README = REPO / "README.md"
TRAINING = REPO / "training"

# Exact parameter counts (v3: DualBranchPerfect state_dict; Coherent: printed by its notebook;
# ModernBERT: sum of tensor shapes in model.safetensors, all F32).
PARAMS = {"v3": 4_389_762, "coherent": 729_026, "modernbert": 149_606_402}

N_TEST = 19998
TOL = 5e-3  # half a displayed rounding unit

failures = []
checks = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global checks
    checks += 1
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failures.append(f"{name}: {detail}")


def close(a: float, b: float, tol: float = TOL) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


# README model label -> JSON model label
ALIAS = {
    "Random Forest": "Random Forest",
    "XGBoost": "XGBoost",
    "Dual-Branch v3": "Dual-Branch (v3)",
    "Dual-Branch Coherent": "Dual-Branch Coherent",
    "ModernBERT-Base": "ModernBERT-Base",
    "Ensemble 1 (BERT + v3)": "Ensemble (BERT + Dual v3)",
    "Ensemble 2 (BERT + Coh)": "Ensemble (BERT + Dual Coh)",
}


def parse_table(block: str) -> list[list[str]]:
    """Extract markdown table rows (split on |) from a section block."""
    rows = []
    for line in block.splitlines():
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and not set(cells[0]) <= set("- :"):  # skip separator rows
                rows.append(cells)
    return rows


def numeric(cell: str) -> float:
    return float(re.sub(r"[^0-9.\-]", "", cell))


def verify_markdown_table(readme: str, json_rows: list[dict], section: str,
                          json_keys: list[str], is_percent: list[bool],
                          row_name_re: str) -> None:
    print(f"\n{section}")
    pattern = re.escape(section) + r"(.*?)(?=^#{2,3} |\Z)"
    block = re.search(pattern, readme, re.S | re.M)
    rows = parse_table(block.group(0) if block else "")
    table = [r for r in rows if re.search(row_name_re, r[0])]
    check(f"{section}: all 7 model rows present", len(table) == 7, f"found {len(table)}")
    if len(table) != 7:
        return
    by_json = {r["Model"]: r for r in json_rows}
    for cells in table:
        m = re.search(row_name_re, cells[0])
        if m is None:  # header or non-model row
            continue
        readme_name = m.group(1).strip()
        json_name = ALIAS.get(readme_name)
        if json_name is None:
            check(f"{section}: '{readme_name}' known", False, "no JSON alias")
            continue
        row = by_json[json_name]
        ok_all, bad = True, []
        for i, key in enumerate(json_keys):
            col = cells[i + 1]
            if is_percent[i]:
                ok = close(numeric(col), row[key] * 100, tol=0.05)
            else:
                ok = close(numeric(col), row[key], tol=0.005)
            if not ok:
                ok_all = False
                bad.append(f"{key}: README={col} JSON={row[key]:.6f}")
        check(f"{section}: {readme_name}", ok_all, "; ".join(bad))


def nb_text(path: Path) -> str:
    """All text outputs (streams and text/plain results) of an executed notebook."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            if "text" in out:
                chunks.append("".join(out["text"]))
            elif "data" in out and "text/plain" in out["data"]:
                chunks.append("".join(out["data"]["text/plain"]))
    return "\n".join(chunks)


def _grab(pattern: str, text: str, what: str) -> tuple:
    m = re.search(pattern, text)
    if m is None:
        raise ValueError(f"pattern for {what} not found in notebook output")
    return tuple(float(g) for g in m.groups())


def notebook_val_metrics() -> dict:
    """Validation metrics at tau=0.5 as printed by the executed notebooks / stored baseline JSONs.
    Values are (wl_macro, acc, f1, auc); acc/f1/auc are None where a notebook does not print them."""
    out = {}
    for key, fn in (("Random Forest", "rf"), ("XGBoost", "xgb")):
        v = json.loads((TRAINING / "results" / "baselines" / f"{fn}_metrics.json").read_text(encoding="utf-8"))["val"]
        out[key] = (v["wordlist_macro_recall"], v["acc"], v["f1"], v["auc"])

    t = nb_text(TRAINING / "03_dual_branch_v3.ipynb")
    acc, f1, auc = _grab(r'"val": \{\s*"acc": ([\d.]+),\s*"f1": ([\d.]+),\s*"auc": ([\d.]+)', t, "v3 val acc/f1/auc")
    (wl,) = _grab(r'"best_wordlist_macro_recall": ([\d.]+)', t, "v3 best WL macro")
    out["Dual-Branch v3"] = (wl, acc, f1, auc)

    t = nb_text(TRAINING / "05_dual_branch_coherent.ipynb")
    acc, f1, auc = _grab(r"Accuracy: ([\d.]+) \| F1: ([\d.]+) \| AUC: ([\d.]+)", t, "Coherent val acc/f1/auc")
    (wl,) = _grab(r"Best Val Wordlist Macro-Recall: ([\d.]+)", t, "Coherent best WL macro")
    (params,) = _grab(r"Total trainable parameters: ([\d,]+)", t.replace(",", ""), "Coherent params")
    out["Dual-Branch Coherent"] = (wl, acc, f1, auc)
    out["_coherent_params"] = int(params)

    t = nb_text(TRAINING / "04_modernbert_finetune.ipynb")
    acc, f1, auc = _grab(r"VAL-UNSEEN OVERALL\D+Acc: ([\d.]+) \| F1: ([\d.]+) \| AUC: ([\d.]+)", t, "ModernBERT val acc/f1/auc")
    (wl,) = _grab(r"FINAL WORDLIST MACRO-RECALL: ([\d.]+)", t, "ModernBERT WL macro")
    out["ModernBERT-Base"] = (wl, acc, f1, auc)

    t = nb_text(TRAINING / "experiments" / "v2_gate_fix.ipynb")
    (wl,) = _grab(r'"best_wordlist_macro_recall": ([\d.]+)', t, "v2 best WL macro")
    out["v2"] = (wl, None, None, None)
    t = nb_text(TRAINING / "experiments" / "a1_mean_pool.ipynb")
    (wl,) = _grab(r"Best wordlist macro-recall ([\d.]+)", t, "A1 best WL macro")
    out["A1"] = (wl, None, None, None)
    return out


def verify_notebook_numbers(readme: str, bench: dict) -> None:
    print("\n== Validation numbers vs executed notebooks ==")
    try:
        nbv = notebook_val_metrics()
    except (OSError, ValueError, KeyError) as e:
        check("notebook outputs readable", False, str(e))
        return
    check("Coherent parameter count printed by its notebook = 729,026",
          nbv["_coherent_params"] == PARAMS["coherent"], f"got {nbv['_coherent_params']}")

    # Section 5 notebook map: Val WL macro @0.5 (4 dp) and Test WL macro @0.5 (3 dp)
    block = re.search(r"### Notebook → model → weights map(.*?)(?=^### )", readme, re.S | re.M)
    rows = parse_table(block.group(1) if block else "")
    by_nb = {}
    for r in rows:
        m = re.search(r"`([^`]+)`", r[0])
        if m and len(r) >= 6:
            by_nb[m.group(1)] = r
    expect = {
        "01_rf_baseline": ("Random Forest", True), "02_xgboost_baseline": ("XGBoost", True),
        "03_dual_branch_v3": ("Dual-Branch v3", True), "04_modernbert_finetune": ("ModernBERT-Base", True),
        "05_dual_branch_coherent": ("Dual-Branch Coherent", True),
        "experiments/v2_gate_fix": ("v2", False), "experiments/a1_mean_pool": ("A1", False),
    }
    bench_name = {"Random Forest": "Random Forest", "XGBoost": "XGBoost", "Dual-Branch v3": "Dual-Branch (v3)",
                  "ModernBERT-Base": "ModernBERT-Base", "Dual-Branch Coherent": "Dual-Branch Coherent"}
    for nb, (key, has_test) in expect.items():
        r = by_nb.get(nb)
        if r is None:
            check(f"notebook map row present: {nb}", False, "row not found")
            continue
        val_ok = close(numeric(r[3]), nbv[key][0], tol=5.1e-5)
        check(f"notebook map {nb}: val WL macro {r[3]} = notebook {nbv[key][0]:.4f}", val_ok)
        if has_test:
            tv = bench[bench_name[key]]["Overall Wordlist Macro"]
            check(f"notebook map {nb}: test WL macro {r[4]} = metrics JSON {tv:.4f}", close(numeric(r[4]), tv, tol=5.1e-4))
        else:
            check(f"notebook map {nb}: no test number claimed", r[4].strip() in ("—", "-"))

    # Section 7: Val Acc, Test Acc, Val F1, Test F1, Val WL, Test WL, Val AUC, Test AUC
    block = re.search(r"## 7\. Validation → Test Generalization Dynamics(.*?)(?=^---|\Z)", readme, re.S | re.M)
    rows = [r for r in parse_table(block.group(1) if block else "") if r[0] in
            ("Random Forest", "XGBoost", "Dual-Branch v3", "Dual-Branch Coherent", "ModernBERT-Base")]
    check("section 7: all 5 model rows present", len(rows) == 5, f"found {len(rows)}")
    for r in rows:
        key = r[0]
        wl, acc, f1, auc = nbv[key]
        bm = bench[bench_name[key]]
        ok = [close(numeric(r[1]), acc * 100, tol=0.05), close(numeric(r[3]), f1, tol=5.1e-5),
              close(numeric(r[5]), wl * 100, tol=0.05), close(numeric(r[7]), auc, tol=5.1e-5),
              close(numeric(r[6].split("(")[0]), bm["Overall Wordlist Macro"] * 100, tol=0.05),
              close(numeric(r[8]), bm["ROC-AUC"], tol=5.1e-5)]
        names = ["val acc", "val F1", "val WL macro", "val AUC", "test WL macro", "test AUC"]
        check(f"section 7: {key}: val acc/F1/WL/AUC match notebooks, test WL/AUC match JSON", all(ok),
              "; ".join(n for n, o in zip(names, ok) if not o))
        # printed deltas must equal the difference of the printed values
        d_wl = numeric(r[6].split("(")[1]) * (1 if "↑" in r[6] else -1)
        check(f"section 7: {key}: test-val WL delta {d_wl:+.2f} consistent",
              close(numeric(r[6].split("(")[0]) - numeric(r[5]), d_wl, tol=0.011))


def verify_ablation_and_intervals(readme: str, data: dict) -> None:
    print("\n== One-change ablation and 95% intervals ==")
    try:
        abl = json.loads((TRAINING / "results" / "ablation_metrics.json").read_text(encoding="utf-8"))
        ci = json.loads((REPO / "reports" / "metrics" / "bootstrap_ci.json").read_text(encoding="utf-8"))
        paper = (REPO / "paper" / "paper.tex").read_text(encoding="utf-8")
        findings = (REPO / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
        v3_nb = nb_text(TRAINING / "03_dual_branch_v3.ipynb")
        nbv = notebook_val_metrics()
    except (OSError, ValueError, KeyError) as e:
        check("ablation artifacts readable", False, str(e))
        return

    ABL = "v3 + coherence (ablation)"
    sizes = {"ngioweb": 2000, "pizd": 2000, "matsnu": 2000, "tinba": 2000, "murofet": 2000, "legit": 9998}

    # the ablation's own numbers are consistent with each other
    t, v = abl["test"], abl["val"]
    fam = t["per_family_recall"]
    check("ablation parameter count 4,410,818", abl["params"] == 4_410_818, str(abl["params"]))
    check("ablation test WL macro = mean of its three families",
          close(t["wordlist_macro_recall"], (fam["ngioweb"] + fam["pizd"] + fam["matsnu"]) / 3, tol=1e-9))
    check("ablation false positives = FPR x 9,998", t["false_positives"] == round(t["benign_fpr"] * sizes["legit"]))
    check("ablation val WL macro = best value in its training history",
          close(v["wordlist_macro_recall"], abl["history"]["best_val_wordlist_macro_recall"], tol=1e-9))

    # interval file agrees with the committed point estimates and with the binomial formula
    recalls = dict(data["per_family_breakdown"])
    recalls[ABL] = fam
    bad = []
    for system, m in ci["test"].items():
        for key, x in m.items():
            if not x["lo"] - 2e-3 <= x["point"] <= x["hi"] + 2e-3:
                bad.append(f"{system}/{key}: point outside interval")
        for f, n in sizes.items():
            if f == "legit":
                continue
            p = recalls[system][f]
            if not close(m[f]["point"], p, tol=1e-3):
                bad.append(f"{system}/{f}: point {m[f]['point']} vs {p}")
            half = (m[f]["hi"] - m[f]["lo"]) / 2
            if not close(half, 1.96 * math.sqrt(p * (1 - p) / n), tol=2.5e-3):
                bad.append(f"{system}/{f}: half-width {half:.4f}")
    check("interval file: 8 systems, points and widths consistent", len(ci["test"]) == 8 and not bad, "; ".join(bad[:4]))

    pct = lambda x: f"{x * 100:.1f}"
    cols = ["ngioweb", "pizd", "matsnu", "tinba", "murofet", "zero_shot_wl", "wl_macro", "non_wl_macro",
            "benign_fpr", "f1"]
    names = {"Random Forest": ("Random Forest", "Rand.\\ Forest"), "XGBoost": ("XGBoost", "XGBoost"),
             "Dual-Branch (v3)": ("Dual-Branch v3", "Dual v3"), ABL: (ABL, "v3 + coh."),
             "Dual-Branch Coherent": ("Dual-Branch Coherent", "Dual Coherent"),
             "ModernBERT-Base": ("ModernBERT-Base", "ModernBERT"),
             "Ensemble (BERT + Dual v3)": ("Ensemble 1 (BERT + v3)", "Ensemble 1"),
             "Ensemble (BERT + Dual Coh)": ("Ensemble 2 (BERT + Coh)", "Ensemble 2")}
    for system, (md_name, tex_name) in names.items():
        m = ci["test"][system]
        md = f"| {md_name} | " + " | ".join(f"{pct(m[c]['lo'])}\u2013{pct(m[c]['hi'])}" for c in cols) + " |"
        tex = f"{tex_name} & " + " & ".join(f"{pct(m[c]['lo'])}--{pct(m[c]['hi'])}" for c in cols) + " \\\\"
        check(f"README interval row: {md_name}", md in readme)
        check(f"paper interval row: {tex_name}", tex in paper)

    # ablation table: v3 beside v3 + coherence
    v3_t = data["per_family_breakdown"]["Dual-Branch (v3)"]
    a, b = ci["test"]["Dual-Branch (v3)"], ci["test"][ABL]
    va, vb = ci["val"]["Dual-Branch (v3)"]["wl_macro"], ci["val"][ABL]["wl_macro"]
    pairs = {
        "Val WL macro": (nbv["Dual-Branch v3"][0], va, v["wordlist_macro_recall"], vb),
        "Test WL macro": (a["wl_macro"]["point"], a["wl_macro"], b["wl_macro"]["point"], b["wl_macro"]),
        "ngioweb": (v3_t["ngioweb"], a["ngioweb"], fam["ngioweb"], b["ngioweb"]),
        "pizd": (v3_t["pizd"], a["pizd"], fam["pizd"], b["pizd"]),
        "matsnu": (v3_t["matsnu"], a["matsnu"], fam["matsnu"], b["matsnu"]),
        "Test benign FPR": (1 - v3_t["legit"], a["benign_fpr"], t["benign_fpr"], b["benign_fpr"]),
    }
    for label, (p3, c3, pa, ca) in pairs.items():
        cell = lambda p, c, unit, dash: f"{p * 100:.2f}{unit} ({pct(c['lo'])}{dash}{pct(c['hi'])})"
        tex = f"& {cell(p3, c3, '', '--')} & {cell(pa, ca, '', '--')} \\\\"
        md = f"| {cell(p3, c3, '%', chr(8211))} | {cell(pa, ca, '%', chr(8211))} |"
        check(f"paper ablation row: {label}", tex in paper, tex)
        check(f"README + FINDINGS ablation row: {label}", md in readme and md in findings, md)
    auc = abl["bootstrap_95ci"]["test"]["roc_auc"]
    auc_cell = f"{t['roc_auc']:.4f} ({auc['lo']:.3f}--{auc['hi']:.3f})"
    check("paper ablation ROC-AUC with interval", auc_cell in paper, auc_cell)

    # matched false-positive rate
    by_target = {r["target"]: r for r in abl["matched_fpr_test_threshold_from_test"]}
    by_val = {r["target"]: r for r in abl["matched_fpr_test_threshold_from_val"]}
    spread = 0.0
    for target in ("ModernBERT@0.5 (4.44%)", "Coherent@0.5 (13.77%)", "v3@0.5 (14.45%)"):
        m = ci["matched_fpr_ablation"][target]
        fams = ("ngioweb", "pizd", "matsnu")
        tex = "v3 + coh. & " + " & ".join(
            f"{by_target[target][f] * 100:.2f} ({pct(m[f]['lo'])}--{pct(m[f]['hi'])})" for f in fams) + " \\\\"
        check(f"paper matched-FPR row: {target}", tex in paper, tex)
        spread = max([spread] + [abs(by_target[target][f] - by_val[target][f]) * 100 for f in fams])
    check("matched-FPR: val-chosen thresholds move recall by at most 1.2 points", spread <= 1.2 + 1e-6, f"{spread:.3f}")

    # differences quoted in the text
    ref = {k: data["per_family_breakdown"][k] for k in data["per_family_breakdown"]}
    coh, bert = ref["Dual-Branch Coherent"], ref["ModernBERT-Base"]
    at_v3, at_coh, at_bert = (by_target[x] for x in
                              ("v3@0.5 (14.45%)", "Coherent@0.5 (13.77%)", "ModernBERT@0.5 (4.44%)"))
    quoted = [("test WL gain 3.33", t["wordlist_macro_recall"] - a["wl_macro"]["point"], 3.33),
              ("val WL loss 3.77", nbv["Dual-Branch v3"][0] - v["wordlist_macro_recall"], 3.77),
              ("FPR reduction 1.68", (1 - v3_t["legit"]) - t["benign_fpr"], 1.68),
              ("ngioweb +10.7 at v3 FPR", at_v3["ngioweb"] - v3_t["ngioweb"], 10.7),
              ("pizd +5.3 at v3 FPR", at_v3["pizd"] - v3_t["pizd"], 5.3),
              ("matsnu 2.9 below Coherent", coh["matsnu"] - at_coh["matsnu"], 2.9),
              ("matsnu 5.0 below ModernBERT", bert["matsnu"] - at_bert["matsnu"], 5.0)]
    for label, got, want in quoted:
        check(f"quoted difference: {label}", close(got * 100, want, tol=0.011), f"computed {got * 100:.3f}")
    v3_epochs = [float(x) for x in re.findall(r"Epoch \d+ .*?wordlist macro ([\d.]+)", v3_nb)]
    ab_epochs = abl["history"]["val_wordlist_macro_recall"]
    check("epoch ranges quoted: v3 0.23-0.39, ablation 0.25-0.35",
          bool(v3_epochs) and (round(min(v3_epochs), 2), round(max(v3_epochs), 2),
                               round(min(ab_epochs), 2), round(max(ab_epochs), 2)) == (0.23, 0.39, 0.25, 0.35),
          f"v3 {v3_epochs} ablation {ab_epochs}")


def main() -> int:
    if not METRICS.exists():
        print(f"metrics file missing: {METRICS}")
        return 2
    if not README.exists():
        print(f"README missing: {README}")
        return 2
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    readme = README.read_text(encoding="utf-8")

    bench = data["benchmark_comparison"]
    per_family = data["per_family_breakdown"]
    detailed = data["detailed_metrics"]

    print("== README result tables vs reports/metrics/complete_evaluation_metrics.json ==")

    # 1. Master benchmark table
    verify_markdown_table(
        readme, bench, "### Master table",
        ["Zero-Shot WL (Ngioweb+Pizd)", "Matsnu (Hard Case)", "Overall Wordlist Macro",
         "Non-Wordlist Macro", "Benign Accuracy", "F1-Score", "ROC-AUC", "PR-AUC"],
        [True, True, True, True, True, False, False, False],
        r"\*\*(.+?)\*\*",
    )

    # 2. Per-family table
    fam_keys = ["ngioweb", "pizd", "matsnu", "tinba", "murofet", "legit"]
    fam_rows = [{"Model": m, **{k: v for k, v in vals.items()}} for m, vals in per_family.items()]
    verify_markdown_table(
        readme, fam_rows, "### Per-family recall / benign specificity",
        fam_keys, [True] * 6, r"\*\*(.+?)\*\*",
    )

    # 3. Diagnostics table
    det_keys = ["Accuracy", "Precision", "Recall", "Specificity", "FPR",
                "F1 (Binary)", "MCC", "TP", "FP", "TN", "FN"]
    verify_markdown_table(
        readme, detailed, "### Full diagnostics",
        det_keys, [True] * 5 + [False] * 6, r"\*\*(.+?)\*\*",
    )

    # 4. Confusion-count internal consistency + cross-section agreement
    print("\n== Internal consistency ==")
    bench_by = {r["Model"]: r for r in bench}
    for row in detailed:
        total = row["TP"] + row["FP"] + row["TN"] + row["FN"]
        check(f"confusion counts sum to {N_TEST}: {row['Model']}", total == N_TEST, f"got {total}")
        b = bench_by.get(row["Model"])
        if b:
            check(f"benign specificity agrees across tables: {row['Model']}",
                  close(b["Benign Accuracy"], row["Specificity"], tol=0.01),
                  f"bench={b['Benign Accuracy']:.6f} detailed={row['Specificity']:.6f}")

    # 5. Derived headline claims
    print("\n== Derived headline claims ==")
    b = {r["Model"]: r for r in bench}
    coh = b["Dual-Branch Coherent"]; v3 = b["Dual-Branch (v3)"]; bert = b["ModernBERT-Base"]
    ens2 = b["Ensemble (BERT + Dual Coh)"]

    param_ratio = PARAMS["v3"] / PARAMS["coherent"]
    check("v3 -> Coherent parameter reduction -6.0x (4,389,762 / 729,026)", close(param_ratio, 6.0, tol=0.05),
          f"computed {param_ratio:.3f}")

    rel_wl = (coh["Overall Wordlist Macro"] - v3["Overall Wordlist Macro"]) / v3["Overall Wordlist Macro"]
    check("Coherent vs v3: +21.4% relative WL macro (not a controlled ablation)",
          close(rel_wl * 100, 21.4, tol=0.1), f"computed {rel_wl*100:.2f}%")
    check("Coherent vs v3: +5.46 absolute WL macro points",
          close((coh["Overall Wordlist Macro"] - v3["Overall Wordlist Macro"]) * 100, 5.46, tol=0.05))

    rel_matsnu = (coh["Matsnu (Hard Case)"] - bert["Matsnu (Hard Case)"]) / bert["Matsnu (Hard Case)"]
    check("matsnu inversion +24.4% relative (Coherent vs ModernBERT)",
          close(rel_matsnu * 100, 24.4, tol=0.1), f"computed {rel_matsnu*100:.2f}%")
    check("matsnu detections 352 vs 283 of 2,000",
          close(coh["Matsnu (Hard Case)"] * 2000, 352, tol=0.5)
          and close(bert["Matsnu (Hard Case)"] * 2000, 283, tol=0.5))

    frac = coh["Overall Wordlist Macro"] / bert["Overall Wordlist Macro"]
    check("Coherent reaches 88.6% of ModernBERT WL macro",
          close(frac * 100, 88.6, tol=0.1), f"computed {frac*100:.2f}%")

    print("  -- efficiency table (recall per million parameters) --")
    for name, params, expected in [("Dual-Branch Coherent", 0.73, 42.51),
                                   ("Dual-Branch (v3)", PARAMS["v3"] / 1e6, 5.82),
                                   ("ModernBERT-Base", PARAMS["modernbert"] / 1e6, 0.23)]:
        rpm = b[name]["Overall Wordlist Macro"] * 100 / params
        check(f"{name}: {expected} recall/M-param", close(rpm, expected, tol=0.05),
              f"computed {rpm:.3f}")

    print("  -- ensemble operating point (Ensemble 2) --")
    check("Ensemble 2 non-wordlist macro = 100.00%", close(ens2["Non-Wordlist Macro"] * 100, 100.0, tol=0.01))
    check("Ensemble 2 benign specificity = 94.88%", close(ens2["Benign Accuracy"] * 100, 94.88, tol=0.05))
    check("Ensemble 2 WL macro = 34.25%", close(ens2["Overall Wordlist Macro"] * 100, 34.25, tol=0.05))
    check("Ensemble 2 ROC-AUC = 0.8085", close(ens2["ROC-AUC"], 0.8085, tol=0.0005))

    d = {r["Model"]: r for r in detailed}
    print("  -- SOC false-positive counts --")
    check("ModernBERT 444 FP", d["ModernBERT-Base"]["FP"] == 444)
    check("Coherent 1,377 FP", d["Dual-Branch Coherent"]["FP"] == 1377)
    check("Ensemble 2 512 FP", d["Ensemble (BERT + Dual Coh)"]["FP"] == 512)

    verify_notebook_numbers(readme, b)
    verify_ablation_and_intervals(readme, data)

    print("\n" + "=" * 72)
    if failures:
        print(f"FAILED: {len(failures)} of {checks} checks")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"ALL {checks} CHECKS PASSED — README, FINDINGS and paper numbers checked here match the committed artifacts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
