"""Figures for E10: teachers vs AMR (E10a) and the models trained on them (E10b).

  python scripts/plot_e10.py   ->  runs/e10a/e10.png
Black and white on purpose: identity is carried by marker shape and direct labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
                     "axes.labelcolor": "#111111", "xtick.color": "#555555", "ytick.color": "#555555"})
INK, MID, LIGHT, GRID = "#111111", "#777777", "#BBBBBB", "#E5E5E5"

r = json.load(open("runs/e10a/results.json"))
S, PP = r["summary"], r["per_problem"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.1, 1, 1.1]})

# (a) teachers on the two metrics, 3-budget mean
ax = axes[0]
pts = {"amr_w0": ("AMR（w=0）", "o", LIGHT), "oracle_w0": ("正解から作る（w=0）", "s", INK),
       "search_w0": ("採点で探す（w=0から）", "D", INK), "amr_w3": ("AMR（w=3）", "o", LIGHT),
       "oracle_w3": ("正解から作る（w=3）", "s", MID)}
for k, (lab, mk, col) in pts.items():
    x, y = 100 * S[k]["energy_err_3"], 100 * S[k]["qoi_err_3"]
    ax.scatter(x, y, s=70, marker=mk, color=col, edgecolor=INK, linewidth=0.8, zorder=3)
    off = {"amr_w3": (8, 7), "oracle_w3": (8, -7)}.get(k, (9, 0))
    ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=9, va="center", color=INK)
for a_, b_ in (("amr_w0", "oracle_w0"), ("amr_w0", "search_w0"), ("amr_w3", "oracle_w3")):
    ax.annotate("", xy=(100 * S[b_]["energy_err_3"], 100 * S[b_]["qoi_err_3"]),
                xytext=(100 * S[a_]["energy_err_3"], 100 * S[a_]["qoi_err_3"]),
                arrowprops=dict(arrowstyle="->", color=MID, lw=1, shrinkA=6, shrinkB=6))
ax.set_xlabel("全体の誤差：エネルギーノルム（%）")
ax.set_ylabel("ピーク応力誤差（%）")
ax.set_title("(a) 教師そのもの：同じ要素数2000、40問の平均", loc="left", fontsize=10.5)
ax.grid(color=GRID, lw=0.6)
ax.set_xlim(7.7, 8.3)
ax.text(0.98, 0.98, "左下ほど良い", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=MID)

# (b) per-problem change of peak-stress error vs the AMR with the same w
ax = axes[1]
rows = [("oracle_w0", "amr_w0", "正解から作る\n（w=0）"), ("search_w0", "amr_w0", "採点で探す\n（w=0から）"),
        ("oracle_w3", "amr_w3", "正解から作る\n（w=3）")]
rng = np.random.default_rng(0)
for i, (n, b, lab) in enumerate(rows):
    d = np.array([100 * (p[n]["qoi_err_3"] / p[b]["qoi_err_3"] - 1) for p in PP])
    ax.scatter(i + rng.uniform(-0.18, 0.18, d.size), d, s=14, color=MID, alpha=0.8, zorder=2)
    ax.hlines(np.median(d), i - 0.28, i + 0.28, color=INK, lw=2.2, zorder=3)
    win = np.mean(d < 0)
    ax.annotate(f"勝ち {win:.0%}\n中央値 {np.median(d):+.1f}%", (i, d.max()), xytext=(0, 8),
                textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(len(rows)), [x[2] for x in rows])
ax.set_ylabel("ピーク応力誤差の変化（%、同じ w の AMR 比）")
ax.set_title("(b) 問題ごとの比較：0 より下が AMR に勝ち", loc="left", fontsize=10.5)
ax.grid(axis="y", color=GRID, lw=0.6)
lo, hi = ax.get_ylim()
ax.set_ylim(lo, hi + 0.25 * (hi - lo))

# (c) models trained on each teacher (E10b), peak-stress error per seed
ax = axes[2]


def seeds(prefix: str, key: str):
    out = []
    for s in range(3):
        f = Path(f"runs/{prefix}_s{s}/results.json")
        if f.exists():
            out.append(100 * json.load(open(f))[key]["qoi_err"]["mean_error"]["model"])
    return out


groups = [("unet16", "AMR 教師（E3）", "o", "white"), ("unet16_oracle", "正解から作る教師", "s", INK),
          ("unet16_search", "採点で探す教師", "D", INK)]
groups = [g for g in groups if seeds(g[0], "test")]
for j, key in enumerate(("test", "ood")):
    base = json.load(open(f"runs/unet16_s0/results.json"))[key]["qoi_err"]["mean_error"]
    for i, (pre, lab, mk, fc) in enumerate(groups):
        v = seeds(pre, key)
        x = j * (len(groups) + 1) + i
        ax.scatter([x] * len(v), v, s=40, marker=mk, facecolor=fc, edgecolor=INK, linewidth=0.9, zorder=3)
        ax.hlines(np.mean(v), x - 0.3, x + 0.3, color=INK, lw=2, zorder=4)
    x0, x1 = j * (len(groups) + 1) - 0.5, j * (len(groups) + 1) + len(groups) - 0.5
    for name, ls, lab in (("amr", "-", "AMR（解析7回）"), ("heuristic", ":", "人のルール")):
        ax.hlines(100 * base[name], x0, x1, color=MID, lw=1, ls=ls)
        ax.text(x1, 100 * base[name], " " + lab, va="center", fontsize=8, color=MID)
ax.set_xticks([j * (len(groups) + 1) + (len(groups) - 1) / 2 for j in range(2)], ["test", "ood（未知の切り欠き）"])
for i, (pre, lab, mk, fc) in enumerate(groups):
    ax.scatter([], [], marker=mk, facecolor=fc, edgecolor=INK, label=lab)
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
ax.set_ylabel("ピーク応力誤差（%）")
ax.set_title("(c) 各教師で学んだモデル（解析1回、3シード）", loc="left", fontsize=10.5)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_xlim(-0.7, 2 * (len(groups) + 1) - 0.3 + 1.2)

fig.tight_layout()
fig.savefig("runs/e10a/e10.png", dpi=160)
print("saved runs/e10a/e10.png")
