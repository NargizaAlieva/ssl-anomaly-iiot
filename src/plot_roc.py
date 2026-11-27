import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

SCENARIOS = ["S1", "S2", "S3", "LOLO0", "LOLO1", "LOLO2", "LOLO3"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
GREY, INK = "#9A9A9A", "#222222"


def load_runs(specs):
    runs = {}
    for spec in specs:
        label, folder = spec.split("=", 1)
        runs[label] = {}
        for f in sorted(glob.glob(os.path.join(folder, "scores_*_seed*.npz"))):
            name, seed = re.match(r"scores_(\w+)_seed(\d+)\.npz$", os.path.basename(f)).groups()
            runs[label].setdefault(name, {})[int(seed)] = np.load(f)
        print(f"{label}: {sum(len(v) for v in runs[label].values())} score files in {folder}")
    return runs


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#EBEBEB", lw=0.6)


def plot_roc(runs, out):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), dpi=200)
    for ax, sc in zip(axes.flat, SCENARIOS):
        lines = []
        for color, (label, data) in zip(COLORS, runs.items()):
            aucs = []
            for seed, d in sorted(data.get(sc, {}).items()):
                y, s = d["y_test"], d["s_test"]
                fpr, tpr, _ = roc_curve(y, s)
                ax.plot(fpr, tpr, color=color, lw=1.2, alpha=0.8)
                alarm = s > float(d["threshold"])
                ax.scatter(alarm[y == 0].mean(), alarm[y == 1].mean(), s=36, color=color,
                           edgecolor="white", linewidth=1, zorder=3)
                aucs.append(roc_auc_score(y, s))
            if aucs:
                lines.append(f"{label}: AUC {np.mean(aucs):.3f}")
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":")
        ax.set_title(sc, fontsize=11, loc="left")
        ax.text(0.97, 0.05, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                color=INK)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("false alarm rate (FPR)")
    for ax in axes[:, 0]:
        ax.set_ylabel("detection rate (TPR)")

    leg = axes.flat[-1]
    leg.axis("off")
    for color, label in zip(COLORS, runs):
        leg.plot([], [], color=color, lw=1.5, label=f"{label} (one line per seed)")
        leg.scatter([], [], s=36, color=color, edgecolor="white", label=f"{label}: operating point at threshold")
    leg.legend(loc="center", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    print("saved", out)


def plot_scores(runs, scenarios, seed, out):
    fig, axes = plt.subplots(len(runs), len(scenarios), figsize=(5.2 * len(scenarios), 2.9 * len(runs)),
                             dpi=200, squeeze=False)
    for r, (label, data) in enumerate(runs.items()):
        for c, sc in enumerate(scenarios):
            ax = axes[r, c]
            d = data.get(sc, {}).get(seed)
            if d is None:
                ax.set_axis_off()
                continue
            y, s, v = d["y_test"], d["s_test"], d["s_val"]
            allv = np.concatenate([s, v])
            lo = max(allv[allv > 0].min(), 1e-6)
            bins = np.logspace(np.log10(lo), np.log10(allv.max()), 50)
            groups = [(v, GREY, "normal, validation (sets threshold)"), (s[y == 0], COLORS[0], "normal, test"),
                      (s[y == 1], COLORS[1], "fault, test")]
            for vals, color, name in groups:
                ax.hist(vals, bins=bins, color=color, alpha=0.55, density=True, label=name)
            thr = float(d["threshold"])
            ax.axvline(thr, color=INK, ls="--", lw=1)
            far = (s[y == 0] > thr).mean()
            ax.set_xscale("log")
            ax.set_yticks([])
            ax.set_title(f"{label} - {sc} (seed {seed})   FAR {far:.2f}", fontsize=10, loc="left")
            style(ax)
            if r == len(runs) - 1:
                ax.set_xlabel("anomaly score (log)")
    axes[0, -1].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help='e.g. "SimCLR=results/simclr_global"')
    p.add_argument("--hist", nargs="+", default=["S2", "LOLO3"], help="scenarios for the score histograms")
    p.add_argument("--seed", type=int, default=1, help="seed for the score histograms")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = load_runs(args.runs)
    plot_roc(runs, os.path.join(args.out, "fig_roc.png"))
    plot_scores(runs, args.hist, args.seed, os.path.join(args.out, "fig_scores.png"))


if __name__ == "__main__":
    main()