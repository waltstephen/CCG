#!/usr/bin/env python
"""Draw Figure 1 (learned causal subgraph, Ohsumed-ML) and Figure 2 (number of players, 20NG) from the logged runs.

    python paper/make_figures.py [--runs runs] [--out paper_outputs]

Figure 1 reads ``runs/ohsumed_ml/ccg/s1/graph.npz`` (learned W^(1), active edges, initial weights w̃, player of every
label) and ``runs/ohsumed_ml/labels.json``; Figure 2 reads ``results.json`` of ``runs/20ng/players/n<N>/s1`` and,
for N = 5, ``runs/20ng/ccg/s1``. Writes ``<out>/fig{1,2}.{png,pdf}`` and ``<out>/fig1.json`` (the drawn edges).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

PLAYERS = [1, 2, 3, 4, 5, 6, 8, 10]
METRIC_NAMES = {"map": "mAP", "micro_f1": "Micro-F1", "macro_f1": "Macro-F1"}


def save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {out}/{name}.{{png,pdf}}")


def fig1_data(runs: Path, focus: str = "cardiovascular", n_nodes: int = 10, k: int = 12) -> dict:
    """The ``k`` strongest learned edges among ``focus`` and its ``n_nodes - 1`` strongest partners."""
    g = np.load(runs / "ohsumed_ml/ccg/s1/graph.npz")
    W, E, ideal, owner = g["W"], g["edges"].astype(bool), g["ideal"], g["owner"]
    labels = json.loads((runs / "ohsumed_ml/labels.json").read_text())
    names, counts = labels["names"], labels["train_counts"]
    L = len(W)
    off = ~np.eye(L, dtype=bool)
    S = np.where(off, np.maximum(W, W.T), -np.inf)          # undirected strength of a label pair
    nodes = [i for i, nm in enumerate(names) if focus in nm.lower()]
    for f in list(nodes):
        for j in np.argsort(-S[f]):
            if len(nodes) >= n_nodes:
                break
            if j not in nodes:
                nodes.append(int(j))
    pairs = sorted(((i, j) for a, i in enumerate(nodes) for j in nodes[a + 1:]), key=lambda p: -S[p])
    edges = []
    for i, j in pairs[:k]:
        d = (i, j) if W[i, j] >= W[j, i] else (j, i)         # (effect, cause): the direction with the larger weight
        edges.append({"effect": names[d[0]], "cause": names[d[1]], "w": float(W[d]), "ideal": float(ideal[d]),
                      "active": bool(E[d]), "same_player": bool(owner[d[0]] == owner[d[1]])})
    drift = np.abs(W - ideal)[off]
    return {"run": "ohsumed_ml/ccg/s1", "focus": focus,
            "nodes": [{"name": names[i], "train_count": int(counts[i]), "player": int(owner[i])} for i in nodes],
            "edges": edges, "n_labels": int(L), "n_active_edges": int((E & off).sum()),
            "drift_mean": float(drift.mean()), "drift_max": float(drift.max())}


def _wrap(name: str, width: int = 16) -> list:
    lines, cur = [], ""
    for word in name.split():
        if cur and len(cur) + 1 + len(word) > width:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    return lines + [cur]


def fig1(runs: Path, out: Path, plt) -> None:
    d = fig1_data(runs)
    (out / "fig1.json").write_text(json.dumps(d, indent=1) + "\n")
    fig, ax = plt.subplots(figsize=(7.5, 6.8))
    names = [n["name"] for n in d["nodes"]]
    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(names), endpoint=False)
    pos = {n: (np.cos(t), np.sin(t)) for n, t in zip(names, ang)}
    for e in d["edges"]:
        (x1, y1), (x2, y2) = pos[e["cause"]], pos[e["effect"]]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color="0.55", lw=1 + 3 * e["w"], shrinkA=22, shrinkB=22))
        lx, ly = x1 + 0.42 * (x2 - x1), y1 + 0.42 * (y2 - y1)   # off-centre, so labels of crossing edges do not stack
        ax.text(lx, ly, f"{e['w']:.2f}", color="red", fontsize=8, ha="center", va="center", zorder=3,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    for n, (x, y) in pos.items():
        ax.scatter([x], [y], s=1100, color="#89cff0", zorder=2)
        ax.text(x, y, "\n".join(_wrap(n)), ha="center", va="center", fontsize=7, weight="bold", zorder=4)
    ax.set_title(f"Learned causal graph $W^{{(1)}}$ of CCG on Ohsumed-ML: the {len(d['edges'])} strongest edges among "
                 f"the labels closest to '{d['focus']}'\nmean |W - w̃| over all label pairs {d['drift_mean']:.3f}; "
                 f"{d['n_active_edges']} active edges", fontsize=9)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.3, 1.3)
    ax.axis("off")
    save(fig, out, "fig1")


def fig2(runs: Path, out: Path, plt) -> None:
    points = []
    for n in PLAYERS:
        run = runs / ("20ng/ccg/s1" if n == 5 else f"20ng/players/n{n}/s1")
        r = json.loads((run / "results.json").read_text())["test"]
        points.append({"n": n, **{k: r[k] for k in METRIC_NAMES}})
    fig, ax = plt.subplots(figsize=(6, 4))
    ns = [p["n"] for p in points]
    series = [("map", "o-", "#1b9e77"), ("micro_f1", "s-", "#d95f02"), ("macro_f1", "^--", "#7570b3")]
    for key, style, color in series:
        ax.plot(ns, [p[key] for p in points], style, color=color, label=METRIC_NAMES[key])
    for key, _, color in series:   # peak value above its marker, or below when another series passes just above
        ys = [p[key] for p in points]
        best = int(np.argmax(ys))
        above = [points[best][k] - ys[best] for k, _, _ in series if k != key]
        dy = -11 if any(0 < a < 0.25 for a in above) else 6
        ax.annotate(f"{ys[best]:.2f}", (ns[best], ys[best]), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=7, color=color)
    ax.set_xticks(PLAYERS)
    ax.set_xlabel("Number of players (N)")
    ax.set_ylabel("20NG test score (%), seed 1")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)
    save(fig, out, "fig2")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="paper_outputs")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig1(runs, out, plt)
    fig2(runs, out, plt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
