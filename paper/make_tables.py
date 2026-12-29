#!/usr/bin/env python
"""Build Table 1, Table 2, Table 4, the Figure 2 numbers and the inference-cost table from the logged runs.

    python paper/make_tables.py [--runs runs] [--results results] [--out paper_outputs]

Reads ``runs/<dataset>/<method>/s<seed>/results.json`` (and ``results/inference_cost.json``) and writes
``<out>/<name>.md``, ``<out>/<name>.tex`` and ``<out>/<name>.json`` (every cell with the run directories it comes
from) for table1, table2, table4, fig2 and inference_cost.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

DATASET_NAMES = {"20ng": "20NG", "dbpedia_lt": "DBpedia-LT", "ohsumed_ml": "Ohsumed-ML", "rcv1": "RCV1-v2"}
METRIC_NAMES = {"map": "mAP", "micro_f1": "Micro-F1", "macro_f1": "Macro-F1"}

# Table 1: Rare-F1@p (test, seeds 1-3). RCV1-v2 is scored on its fixed 50,000-document test subset: results key
# ``test_50k`` for CCG / RoBERTa (they also predict the full test split, key ``test``); the graph baselines' ``test``
# is that subset.
TABLE1_COLS = [("20ng", 30), ("20ng", 50), ("dbpedia_lt", 30), ("dbpedia_lt", 40), ("ohsumed_ml", 40),
               ("ohsumed_ml", 50), ("rcv1", 40), ("rcv1", 50)]
TABLE1_ROWS = [("RoBERTa", "roberta"), ("HGAT", "hgat"), ("HyperGAT", "hypergat"), ("TextGCN", "textgcn"),
               ("DADGNN", "dadgnn"), ("TextING", "texting"), ("CCG", "ccg")]
ENCODER_METHODS = {"ccg", "roberta"}
SEEDS = [1, 2, 3]

# Table 2 (DBpedia-LT, test, seed 1)
TABLE2_ROWS = [("CCG (full)", "dbpedia_lt/ccg"), ("w/o CGM", "dbpedia_lt/ablation/wo_cgm"),
               ("w/o CCR", "dbpedia_lt/ablation/wo_ccr"), ("w/o CIL", "dbpedia_lt/ablation/wo_cil"),
               ("w/o MPD", "dbpedia_lt/ablation/wo_mpd"), ("w/o RLE", "dbpedia_lt/ablation/wo_rle")]
# Table 4 (DBpedia-LT, test, seed 1): (setting, value, run group); the default value of every group is the full model
TABLE4_GROUPS = [
    ("γ", [("0.2", "sensitivity/gamma0.2"), ("0.5", None), ("0.8", "sensitivity/gamma0.8")]),
    ("η", [("1.0", "sensitivity/eta1.0"), ("1.5", None), ("2.0", "sensitivity/eta2.0"), ("2.5", "sensitivity/eta2.5")]),
    ("γ_R", [("0.5", "sensitivity/gammaR0.5"), ("1.0", None), ("1.5", "sensitivity/gammaR1.5")]),
    ("M", [("1", "sensitivity/M1"), ("3", None), ("5", "sensitivity/M5")]),
]
TABLE4_TITLES = {"γ": "γ (prior mix of co-occurrence and label semantics in w̃)", "η": "η (rare-edge factor in L_causal)",
                 "γ_R": "γ_R (final counterfactual-reward weight)", "M": "M (CIL views per document)"}
ABLATION_METRICS = ["map", "rare_f1@20"]
# Figure 2 (20NG, test, seed 1): N = 5 is the Table 1 CCG run
PLAYERS = [1, 2, 3, 4, 5, 6, 8, 10]


def metric_name(key: str) -> str:
    if key.startswith("rare_f1@"):
        return f"Rare-F1@{key.split('@')[1]}"
    return METRIC_NAMES.get(key, key)


def load(runs: Path, group: str, seed: int) -> dict:
    path = runs / group / f"s{seed}" / "results.json"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())


_TEX_GREEK = {"γ_R": "$\\gamma_R$", "γ": "$\\gamma$", "η": "$\\eta$", "w̃": "$\\tilde{w}$"}


def tex(text: str) -> str:
    return "".join(_TEX_GREEK.get(p) or p.replace("_", "\\_").replace("%", "\\%")
                   for p in re.split("(γ_R|γ|η|w̃)", text))


def write(out: Path, name: str, data: dict, md: list, tx: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    (out / f"{name}.tex").write_text("\n".join(tx) + "\n")
    print(f"wrote {out}/{name}.{{json,md,tex}}")


def table1(runs: Path, out: Path) -> None:
    rows = []
    for name, method in TABLE1_ROWS:
        cells = []
        for ds, cut in TABLE1_COLS:
            key = "test_50k" if (ds == "rcv1" and method in ENCODER_METHODS) else "test"
            vals = [load(runs, f"{ds}/{method}", s)[key][f"rare_f1@{cut}"] for s in SEEDS]
            cells.append({"dataset": ds, "cut": cut, "runs": [f"{ds}/{method}/s{s}" for s in SEEDS], "key": key,
                          "values": vals, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1))})
        rows.append({"name": name, "cells": cells})
    heads = [f"{DATASET_NAMES[ds]} @{cut}" for ds, cut in TABLE1_COLS]
    best = [max(round(r["cells"][i]["mean"], 2) for r in rows) for i in range(len(TABLE1_COLS))]
    md = ["| Method | " + " | ".join(heads) + " |", "|---|" + ":-:|" * len(heads)]
    tx = ["\\begin{tabular}{l" + "c" * len(heads) + "}", "\\toprule",
          "Method & " + " & ".join(heads) + " \\\\", "\\midrule"]
    for r in rows:
        mc, tc = [], []
        for i, c in enumerate(r["cells"]):
            m, sd = f"{c['mean']:.2f}", f"{c['sd']:.2f}"
            bold = round(c["mean"], 2) == best[i]
            mc.append(f"**{m} ± {sd}**" if bold else f"{m} ± {sd}")
            tc.append((f"\\textbf{{{m}}}" if bold else m) + f"$\\pm${sd}")
        md.append(f"| {'**CCG**' if r['name'] == 'CCG' else r['name']} | " + " | ".join(mc) + " |")
        tx.append(f"{r['name']} & " + " & ".join(tc) + " \\\\")
    tx += ["\\bottomrule", "\\end{tabular}"]
    write(out, "table1", {"table": "Rare-F1@p (%), test, mean ± std over seeds 1-3", "seeds": SEEDS, "rows": rows},
          md, tx)


def _metric_table(rows: list, first_heads: list) -> tuple:
    heads = [metric_name(k) for k in ABLATION_METRICS]
    best = {k: max(round(r[k], 2) for r in rows) for k in ABLATION_METRICS}
    md = ["| " + " | ".join(first_heads + heads) + " |", "|" + "---|" * len(first_heads) + ":-:|" * len(heads)]
    tx = ["\\begin{tabular}{" + "l" * len(first_heads) + "c" * len(heads) + "}", "\\toprule",
          " & ".join(first_heads + [tex(h) for h in heads]) + " \\\\", "\\midrule"]
    for r in rows:
        vals = [f"{r[k]:.2f}" for k in ABLATION_METRICS]
        mv = [f"**{v}**" if round(r[k], 2) == best[k] else v for v, k in zip(vals, ABLATION_METRICS)]
        tv = [f"\\textbf{{{v}}}" if round(r[k], 2) == best[k] else v for v, k in zip(vals, ABLATION_METRICS)]
        md.append("| " + " | ".join(r["label"] + mv) + " |")
        tx.append(" & ".join([tex(x) for x in r["label"]] + tv) + " \\\\")
    tx += ["\\bottomrule", "\\end{tabular}"]
    return md, tx


def table2(runs: Path, out: Path) -> None:
    rows = []
    for name, group in TABLE2_ROWS:
        r = load(runs, group, 1)["test"]
        rows.append({"name": name, "run": f"{group}/s1", "label": [name], **{k: r[k] for k in ABLATION_METRICS}})
    md, tx = _metric_table(rows, ["Variant"])
    write(out, "table2", {"table": "ablation, DBpedia-LT, test, seed 1", "rows": rows}, md, tx)


def table4(runs: Path, out: Path) -> None:
    rows = []
    for setting, values in TABLE4_GROUPS:
        group_rows = []
        for value, group in values:
            g = f"dbpedia_lt/{group}" if group else "dbpedia_lt/ccg"
            r = load(runs, g, 1)["test"]
            group_rows.append({"setting": setting, "value": value, "default": group is None, "run": f"{g}/s1",
                               **{k: r[k] for k in ABLATION_METRICS}})
        best = max(round(x["rare_f1@20"], 2) for x in group_rows)
        for i, x in enumerate(group_rows):
            x["best_in_group"] = round(x["rare_f1@20"], 2) == best
            x["title"] = TABLE4_TITLES[setting] if i == 0 else ""
        rows += group_rows
    heads = [metric_name(k) for k in ABLATION_METRICS]
    md = ["| Setting | Value | " + " | ".join(heads) + " |", "|---|---|" + ":-:|" * len(heads)]
    tx = ["\\begin{tabular}{llcc}", "\\toprule", "Setting & Value & " + " & ".join(tex(h) for h in heads) + " \\\\",
          "\\midrule"]
    for x in rows:
        setting = x["title"]
        value = f"**{x['value']}**" if x["default"] else x["value"]
        tvalue = f"\\textbf{{{x['value']}}}" if x["default"] else x["value"]
        m, rf = f"{x['map']:.2f}", f"{x['rare_f1@20']:.2f}"
        mrf, trf = (f"**{rf}**", f"\\textbf{{{rf}}}") if x["best_in_group"] else (rf, rf)
        md.append(f"| {setting} | {value} | {m} | {mrf} |")
        tx.append(f"{tex(setting)} & {tvalue} & {m} & {trf} \\\\")
    tx += ["\\bottomrule", "\\end{tabular}"]
    write(out, "table4", {"table": "sensitivity, DBpedia-LT, test, seed 1; bold value = default, bold score = best "
                                   "Rare-F1@20 of the setting", "rows": rows}, md, tx)


def fig2(runs: Path, out: Path) -> None:
    points = []
    for n in PLAYERS:
        group = "20ng/ccg" if n == 5 else f"20ng/players/n{n}"
        r = load(runs, group, 1)["test"]
        points.append({"n": n, "run": f"{group}/s1", **{k: r[k] for k in ("map", "micro_f1", "macro_f1")}})
    keys = ("map", "micro_f1", "macro_f1")
    best = {k: max(round(p[k], 2) for p in points) for k in keys}
    md = ["| N | " + " | ".join(str(p["n"]) for p in points) + " |", "|---|" + ":-:|" * len(points)]
    tx = ["\\begin{tabular}{l" + "c" * len(points) + "}", "\\toprule",
          "$N$ & " + " & ".join(str(p["n"]) for p in points) + " \\\\", "\\midrule"]
    for k in keys:
        vals = [f"{p[k]:.2f}" for p in points]
        md.append(f"| {metric_name(k)} | " + " | ".join(f"**{v}**" if round(p[k], 2) == best[k] else v
                                                         for v, p in zip(vals, points)) + " |")
        tx.append(f"{metric_name(k)} & " + " & ".join(f"\\textbf{{{v}}}" if round(p[k], 2) == best[k] else v
                                                      for v, p in zip(vals, points)) + " \\\\")
    tx += ["\\bottomrule", "\\end{tabular}"]
    write(out, "fig2", {"figure": "number of players N, 20NG, test, seed 1", "points": points}, md, tx)


def inference_cost(results: Path, out: Path) -> None:
    b = json.loads((results / "inference_cost.json").read_text())
    rows = [("parameters", f"{b['params_M']:.1f} M"),
            ("peak allocated GPU memory", f"{b['peak_allocated_GB']:.2f} GB"),
            ("peak reserved GPU memory", f"{b['peak_reserved_GB']:.2f} GB"),
            ("process GPU memory incl. CUDA context", f"{b['process_total_GB']:.2f} GB"),
            ("latency per batch: median / p90", f"{b['latency_ms_median']:.2f} ms / {b['latency_ms_p90']:.2f} ms"),
            ("encoder alone, median", f"{b['encoder_only_ms_median']:.2f} ms"),
            ("throughput", f"{b['throughput_docs_per_s']:,.0f} documents / s")]
    md = ["| Quantity | Value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
    tx = ["\\begin{tabular}{lr}", "\\toprule", "Quantity & Value \\\\", "\\midrule"]
    tx += [k + " & " + v + " \\\\" for k, v in rows] + ["\\bottomrule", "\\end{tabular}"]
    write(out, "inference_cost", {"table": "inference cost", "benchmark": b, "rows": rows}, md, tx)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper_outputs")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    table1(runs, out)
    table2(runs, out)
    table4(runs, out)
    fig2(runs, out)
    inference_cost(Path(a.results), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
