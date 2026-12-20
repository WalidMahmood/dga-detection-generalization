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
  6. ROC-AUC / PR-AUC intervals and recall at matched false-positive rates
     (reports/metrics/score_intervals.json): the re-scoring checks it recorded, the
     table rows in README, FINDINGS and paper, and the comparisons the text states
     (who is ahead, level or behind, at which rates).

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
    quoted = [("test WL gain 3.33", t["wordlist_macro_recall"] - a["wl_macro"]["point"], 3.33),
              ("val WL loss 3.77", nbv["Dual-Branch v3"][0] - v["wordlist_macro_recall"], 3.77),
              ("FPR reduction 1.68", (1 - v3_t["legit"]) - t["benign_fpr"], 1.68)]
    for label, got, want in quoted:
        check(f"quoted difference: {label}", close(got * 100, want, tol=0.011), f"computed {got * 100:.3f}")
    v3_epochs = [float(x) for x in re.findall(r"Epoch \d+ .*?wordlist macro ([\d.]+)", v3_nb)]
    ab_epochs = abl["history"]["val_wordlist_macro_recall"]
    check("epoch ranges quoted: v3 0.23-0.39, ablation 0.25-0.35",
          bool(v3_epochs) and (round(min(v3_epochs), 2), round(max(v3_epochs), 2),
                               round(min(ab_epochs), 2), round(max(ab_epochs), 2)) == (0.23, 0.39, 0.25, 0.35),
          f"v3 {v3_epochs} ablation {ab_epochs}")


def verify_score_intervals(readme: str, data: dict) -> None:
    """ROC/PR-AUC intervals, matched-false-positive-rate recall and the claims built on them."""
    print("\n== ROC/PR-AUC intervals and matched false-positive rates ==")
    try:
        si = json.loads((REPO / "reports" / "metrics" / "score_intervals.json").read_text(encoding="utf-8"))
        abl = json.loads((TRAINING / "results" / "ablation_metrics.json").read_text(encoding="utf-8"))
        paper = (REPO / "paper" / "paper.tex").read_text(encoding="utf-8")
        findings = (REPO / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    except (OSError, ValueError, KeyError) as e:
        check("score-interval artifacts readable", False, str(e))
        return
    T, V, chk = si["test"], si["val"], si["checks"]
    MB, COH, V3, ABL = "ModernBERT-Base", "Dual-Branch Coherent", "Dual-Branch (v3)", "v3 + coherence (ablation)"
    FAMS = ("ngioweb", "pizd", "matsnu")

    # the re-scored scores are the committed ones
    check("re-scoring: v3 validation wordlist macro 0.3892 (CPU)", close(chk["v3_val_wordlist_macro_cpu"], 0.3892, tol=5e-5),
          str(chk["v3_val_wordlist_macro_cpu"]))
    diffs = chk["test_table_max_diff"]
    check("re-scoring reproduces the committed test table for all seven systems",
          len(diffs) == 7 and all(d["family_recall"] <= 1e-3 and d["roc_auc"] <= 5e-4 and d["pr_auc"] <= 5e-4
                                  for d in diffs.values()), str(diffs))
    committed = {r["Model"]: r for r in data["detailed_metrics"]}
    committed[ABL] = {"ROC-AUC": abl["test"]["roc_auc"], "PR-AUC (AP)": abl["test"]["pr_auc"]}
    bad = [s for s in committed if not (close(T["ranking"][s]["roc_auc"]["point"], committed[s]["ROC-AUC"], 5e-4)
                                        and close(T["ranking"][s]["pr_auc"]["point"], committed[s]["PR-AUC (AP)"], 5e-4))]
    check("test ROC-AUC and PR-AUC points equal the committed values", not bad, str(bad))
    ab_bad = []
    for row in abl["matched_fpr_test_threshold_from_test"]:
        key = {"1%": "1%", "5%": "5%", "10%": "10%", "ModernBERT@0.5 (4.44%)": "ModernBERT@0.5",
               "Coherent@0.5 (13.77%)": "Coherent@0.5", "v3@0.5 (14.45%)": "v3@0.5"}[row["target"]]
        ab_bad += [f"{key}/{f}" for f in FAMS if not close(T["matched_fpr"][ABL][key][f]["point"], row[f], 1e-9)]
    check("ablation matched-rate recall equals the ablation notebook's own values", not ab_bad, str(ab_bad))
    outside = [f"{split}/{s}/{m}" for split, S in (("test", T), ("val", V)) for s in S["ranking"]
               for m, x in S["ranking"][s].items() if not x["lo"] <= x["point"] <= x["hi"]]
    check("every ROC/PR-AUC point lies inside its interval", not outside, str(outside[:3]))
    check("all 8 systems have ranking and matched-rate results on both splits",
          all(len(S["ranking"]) == 8 and len(S["matched_fpr"]) == 8 for S in (T, V)))

    # tables, as printed
    names = {"Random Forest": ("Random Forest", "Rand.\\ Forest"), "XGBoost": ("XGBoost", "XGBoost"),
             V3: ("Dual-Branch v3", "Dual v3"), ABL: (ABL, "v3 + coh."), COH: (COH, "Dual Coherent"),
             MB: (MB, "ModernBERT"), "Ensemble (BERT + Dual v3)": ("Ensemble 1 (BERT + v3)", "Ensemble 1"),
             "Ensemble (BERT + Dual Coh)": ("Ensemble 2 (BERT + Coh)", "Ensemble 2")}
    auc = lambda x, d: f"{x['point']:.4f} ({x['lo']:.3f}{d}{x['hi']:.3f})"
    rec = lambda x, d, u="": f"{x['point'] * 100:.2f}{u} ({x['lo'] * 100:.1f}{d}{x['hi'] * 100:.1f})"
    en = "\u2013"
    for s, (md_name, tex_name) in names.items():
        cells = lambda d: [auc(T["ranking"][s]["roc_auc"], d), auc(T["ranking"][s]["pr_auc"], d), auc(V["ranking"][s]["roc_auc"], d)]
        check(f"paper ROC/PR-AUC row: {tex_name}", f"{tex_name} & " + " & ".join(cells("--")) + " \\\\" in paper)
        check(f"README ROC/PR-AUC row: {md_name}", f"| {md_name} | " + " | ".join(cells(en)) + " |" in readme)
    rate = lambda S, t: f"{S['targets'][t] * 100:.2f}"
    four = (MB, COH, V3, ABL)
    for t in ("1%", "ModernBERT@0.5", "Coherent@0.5", "v3@0.5"):
        label = t if t.endswith("%") else rate(T, t) + "%"
        for s in four:
            cols = [T["matched_fpr"][s][t][f] for f in (*FAMS, "wl_macro")]
            tex = f"{names[s][1]} & " + " & ".join(rec(c, "--") for c in cols) + " \\\\"
            md = f"| {label} | {names[s][0]} | " + " | ".join(rec(c, en, "%") for c in cols) + " |"
            check(f"paper matched-rate row: {label} {names[s][1]}", tex in paper)
            check(f"README matched-rate row: {label} {names[s][0]}", md in readme)
            if s in (V3, ABL):
                check(f"FINDINGS matched-rate row: {label} {names[s][0]}", md in findings)
    for S, split in ((V, "Validation"), (T, "Test")):
        for s in four:
            cells = [S["matched_fpr"][s][t]["wl_macro"] for t in ("1%", "5%", "10%", "v3@0.5")]
            tex = f"{names[s][1]} & " + " & ".join(rec(c, "--") for c in cells) + " \\\\"
            md = f"| {split} | {names[s][0]} | " + " | ".join(rec(c, en, "%") for c in cells) + " |"
            check(f"paper validation/test matched row: {split} {names[s][1]}", tex in paper)
            check(f"README + FINDINGS validation/test matched row: {split} {names[s][0]}", md in readme and md in findings)
    for lab, S, m in (("Test ROC-AUC", T, "roc_auc"), ("Test PR-AUC", T, "pr_auc"), ("Val ROC-AUC", V, "roc_auc")):
        r = S["ranking"]
        check(f"paper ablation row: {lab}", f"{lab} & {auc(r[V3][m], '--')} & {auc(r[ABL][m], '--')} \\\\" in paper)
        md = f"| {lab} | {auc(r[V3][m], en)} | {auc(r[ABL][m], en)} |"
        check(f"README + FINDINGS ablation row: {lab}", md in readme and md in findings)

    # the claims the text makes, against the data
    d = lambda S, a, b: S["paired_differences"][f"{a} minus {b}"]
    m_ = lambda S, a, b, t, f: d(S, a, b)["matched_fpr"][t][f]
    targets = list(T["targets"])
    above = lambda x: x["lo"] > 0
    below = lambda x: x["hi"] < 0
    level = lambda x: x["lo"] <= 0 <= x["hi"]
    check("ModernBERT is ahead of Coherent on ngioweb and pizd at every matched rate",
          all(below(m_(T, COH, MB, t, f)) for t in targets for f in ("ngioweb", "pizd")))
    check("ModernBERT is ahead of Coherent on matsnu at every matched rate except 1%",
          all(below(m_(T, COH, MB, t, "matsnu")) for t in targets if t != "1%"))
    check("ModernBERT and Coherent are level on matsnu at 1%", level(m_(T, COH, MB, "1%", "matsnu")))
    check("ModernBERT's wordlist macro-recall is highest of the four at every matched rate, on both splits",
          all(S["matched_fpr"][MB][t]["wl_macro"]["point"] > max(S["matched_fpr"][s][t]["wl_macro"]["point"] for s in (COH, V3, ABL))
              for S in (T, V) for t in S["targets"]))
    check("ensembles do not exceed ModernBERT on any family at ModernBERT's rate",
          all(T["matched_fpr"][e]["ModernBERT@0.5"][f]["point"] < T["matched_fpr"][MB]["ModernBERT@0.5"][f]["point"]
              for e in ("Ensemble (BERT + Dual v3)", "Ensemble (BERT + Dual Coh)") for f in FAMS))
    rates = ("ModernBERT@0.5", "Coherent@0.5", "v3@0.5", "ablation@0.5", "5%", "10%")
    check("ablation adds recall on ngioweb and pizd over v3 at every test rate from 4.44% up",
          all(above(m_(T, ABL, V3, t, f)) for t in rates for f in ("ngioweb", "pizd")))
    check("ablation does not change matsnu recall relative to v3 at any test rate", all(level(m_(T, ABL, V3, t, "matsnu")) for t in targets))
    check("ablation is level with v3 at 1% on test (wordlist macro)", level(m_(T, ABL, V3, "1%", "wl_macro")))
    check("ablation validation wordlist macro vs v3: behind at 13-15%, level at 5% and 10%, ahead at 1%",
          below(m_(V, ABL, V3, "v3@0.5", "wl_macro")) and below(m_(V, ABL, V3, "ablation@0.5", "wl_macro"))
          and level(m_(V, ABL, V3, "5%", "wl_macro")) and level(m_(V, ABL, V3, "10%", "wl_macro"))
          and above(m_(V, ABL, V3, "1%", "wl_macro")))
    check("ablation ROC-AUC vs v3: higher on test, lower on validation",
          above(d(T, ABL, V3)["roc_auc"]) and below(d(V, ABL, V3)["roc_auc"]))
    check("Coherent beats v3 on test at every matched rate from 4.44% up, on all three families",
          all(above(m_(T, COH, V3, t, f)) for t in rates for f in FAMS))
    check("v3 beats Coherent on validation at 10% and above, level at 4.58% and 5%",
          all(below(m_(V, COH, V3, t, "wl_macro")) for t in ("10%", "v3@0.5", "Coherent@0.5"))
          and level(m_(V, COH, V3, "5%", "wl_macro")) and level(m_(V, COH, V3, "ModernBERT@0.5", "wl_macro")))
    check("validation ROC-AUC ranks v3 above ModernBERT (the reverse of test)",
          V["ranking"][V3]["roc_auc"]["point"] > V["ranking"][MB]["roc_auc"]["point"]
          and T["ranking"][V3]["roc_auc"]["point"] < T["ranking"][MB]["roc_auc"]["point"])

    # robustness to choosing the threshold on validation instead
    spread = max(abs(T["matched_fpr"][s][t][f]["point"] - si["val_chosen_threshold_on_test"][s][t][f]) * 100
                 for s in four for t in ("ModernBERT@0.5", "Coherent@0.5", "v3@0.5") for f in FAMS)
    spread_1 = max(abs(T["matched_fpr"][s]["1%"][f]["point"] - si["val_chosen_threshold_on_test"][s]["1%"][f]) * 100
                   for s in four for f in FAMS)
    check("val-chosen thresholds move test recall by at most 1.2 points at 4.44-14.45%", spread <= 1.2 + 1e-6, f"{spread:.3f}")
    check("val-chosen thresholds move test recall by at most 2.65 points at 1%", close(spread_1, 2.65, 1e-6), f"{spread_1:.3f}")

    # numbers quoted in the text
    quoted = [
        ("ablation ngioweb +10.7 over v3 at v3's rate", m_(T, ABL, V3, "v3@0.5", "ngioweb")["point"] * 100, 10.7),
        ("ablation pizd +5.3 over v3 at v3's rate", m_(T, ABL, V3, "v3@0.5", "pizd")["point"] * 100, 5.3),
        ("ablation matsnu 2.90 below Coherent at Coherent's rate", -m_(T, ABL, COH, "Coherent@0.5", "matsnu")["point"] * 100, 2.90),
        ("ablation matsnu 5.10 below ModernBERT at ModernBERT's rate", -m_(T, ABL, MB, "ModernBERT@0.5", "matsnu")["point"] * 100, 5.10),
        ("ModernBERT matsnu +3.90 over Coherent at ModernBERT's rate", -m_(T, COH, MB, "ModernBERT@0.5", "matsnu")["point"] * 100, 3.90),
        ("ModernBERT matsnu +11.55 over Coherent at Coherent's rate", -m_(T, COH, MB, "Coherent@0.5", "matsnu")["point"] * 100, 11.55),
        ("ablation vs v3 validation wordlist macro at v3's rate -2.15", m_(V, ABL, V3, "v3@0.5", "wl_macro")["point"] * 100, -2.15),
        ("ablation vs v3 validation wordlist macro at 1% +2.40", m_(V, ABL, V3, "1%", "wl_macro")["point"] * 100, 2.40),
        ("Coherent vs v3 validation wordlist macro at v3's rate -2.77", m_(V, COH, V3, "v3@0.5", "wl_macro")["point"] * 100, -2.77),
        ("Coherent vs v3 test wordlist macro at v3's rate +6.18", m_(T, COH, V3, "v3@0.5", "wl_macro")["point"] * 100, 6.18),
        ("ablation vs v3 test AUC +0.0227", d(T, ABL, V3)["roc_auc"]["point"], 0.0227),
        ("ablation vs v3 validation AUC -0.0075", d(V, ABL, V3)["roc_auc"]["point"], -0.0075),
        ("Coherent vs v3 test AUC +0.0231", d(T, COH, V3)["roc_auc"]["point"], 0.0231),
        ("Coherent vs v3 validation AUC -0.0237", d(V, COH, V3)["roc_auc"]["point"], -0.0237),
        ("ModernBERT validation false-positive rate 4.58%", V["targets"]["ModernBERT@0.5"] * 100, 4.58),
        ("v3 validation false-positive rate 15.03%", V["targets"]["v3@0.5"] * 100, 15.03),
        ("ablation validation false-positive rate 13.41%", V["targets"]["ablation@0.5"] * 100, 13.41),
        ("Coherent wordlist macro at ModernBERT's rate 15.22%", T["matched_fpr"][COH]["ModernBERT@0.5"]["wl_macro"]["point"] * 100, 15.22),
        ("ModernBERT wordlist macro at its own rate 35.08%", T["matched_fpr"][MB]["ModernBERT@0.5"]["wl_macro"]["point"] * 100, 35.08),
    ]
    for label, got, want in quoted:
        tol = 0.011 if abs(want) > 1 else 5e-5
        check(f"quoted number: {label}", close(got, want, tol), f"computed {got:.4f}")
    # intervals quoted in the paper text, as "lo--hi" of the paired difference
    span = lambda x, k=100: f"{min(abs(x['lo']), abs(x['hi'])) * k:.{2 if k == 100 else 3}f}--{max(abs(x['lo']), abs(x['hi'])) * k:.{2 if k == 100 else 3}f}"
    quoted_spans = [
        ("ablation vs v3 test AUC", span(d(T, ABL, V3)["roc_auc"], 1)),
        ("ablation vs v3 validation AUC", span(d(V, ABL, V3)["roc_auc"], 1)),
        ("Coherent vs v3 test AUC", span(d(T, COH, V3)["roc_auc"], 1)),
        ("Coherent vs v3 validation AUC", span(d(V, COH, V3)["roc_auc"], 1)),
        ("ModernBERT over Coherent on matsnu at 4.44%", span(m_(T, COH, MB, "ModernBERT@0.5", "matsnu"))),
        ("ModernBERT over Coherent on matsnu at 13.77%", span(m_(T, COH, MB, "Coherent@0.5", "matsnu"))),
        ("ablation below Coherent on matsnu at 13.77%", span(m_(T, ABL, COH, "Coherent@0.5", "matsnu"))),
        ("ablation below ModernBERT on matsnu at 4.44%", span(m_(T, ABL, MB, "ModernBERT@0.5", "matsnu"))),
        ("ablation vs v3 validation at v3's rate", span(m_(V, ABL, V3, "v3@0.5", "wl_macro"))),
        ("ablation vs v3 validation at 1%", span(m_(V, ABL, V3, "1%", "wl_macro"))),
        ("Coherent vs v3 validation at v3's rate", span(m_(V, COH, V3, "v3@0.5", "wl_macro"))),
        ("Coherent vs v3 test at v3's rate", span(m_(T, COH, V3, "v3@0.5", "wl_macro"))),
    ]
    for label, text in quoted_spans:
        check(f"paper quotes the interval: {label} ({text})", text in paper)
    x = m_(T, COH, MB, "1%", "matsnu")
    check("paper quotes the 1% matsnu interval (-0.85 to 1.65)",
          f"{x['lo'] * 100:.2f}" == "-0.85" and f"{x['hi'] * 100:.2f}" == "1.65" and "$-0.85$ to 1.65" in paper)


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
    verify_score_intervals(readme, data)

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
