import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NORMAL_FILES = {"97.mat", "98.mat", "99.mat", "100.mat"}
WIN_S = 2048 / 12000
BLUE, ORANGE, INK, MUTED = "#0072B2", "#E69F00", "#222222", "#888888"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=os.path.join("results", "realtime_log.csv"))
    p.add_argument("--bundle", default="deploy")
    p.add_argument("--out", default=os.path.join("results", "fig_realtime_timeline.png"))
    args = p.parse_args()

    df = pd.read_csv(args.log)
    thr = float(np.load(os.path.join(args.bundle, "bundle.npz"))["threshold"])
    t = np.arange(len(df)) * WIN_S
    normal = df["source"].isin(NORMAL_FILES).to_numpy()

    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=200)

    blocks = (df["source"] != df["source"].shift()).cumsum()
    for _, g in df.groupby(blocks, sort=False):
        a, b = t[g.index[0]], t[g.index[-1]] + WIN_S
        if not normal[g.index[0]]:
            ax.axvspan(a, b, color="#F3E3C3", lw=0)
        ax.text((a + b) / 2, 1.02, g["source"].iloc[0].replace(".mat", ""), transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color=MUTED)

    ax.plot(t, df["score"], color=INK, lw=1, zorder=2)
    ax.scatter(t[normal], df["score"][normal], s=12, color=BLUE, zorder=3, label="healthy recording")
    ax.scatter(t[~normal], df["score"][~normal], s=12, color=ORANGE, zorder=3, label="fault recording")
    alarm = df["alarm"].to_numpy()
    ax.scatter(t[alarm], np.full(alarm.sum(), df["score"].max() * 1.15), marker="|", s=40, color="#B22222",
               zorder=3, label="alarm active (3 of 5 windows)")
    ax.axhline(thr, color=INK, ls="--", lw=1)
    ax.text(t[-1], thr, f" threshold {thr:.3f}", va="bottom", ha="right", fontsize=8, color=INK)

    ax.set_yscale("log")
    ax.set_xlim(0, t[-1] + WIN_S)
    ax.set_xlabel("replay time (s)")
    ax.set_ylabel("anomaly score (log)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", lw=0.6)
    ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(args.out)

    fa = df.loc[normal, "anomalous"].mean()
    det = df.loc[~normal, "anomalous"].mean()
    print(f"healthy windows flagged {fa:.3f} | fault windows detected {det:.3f} | saved {args.out}")


if __name__ == "__main__":
    main()