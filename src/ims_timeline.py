import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter
import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis

from export_scores import load_model
from train_ae import DATA_DIR, prepare, scores as ae_scores
from train_simclr import embed, knn_scores


def model_scores(kind, pt, d, norm, device, args):
    feat = "conv" if kind == "simclr" else kind
    data = {"X_train": d["X_train"], "X_val": d["X_val"], "X_val_mon": d["X_val"][:1],
            "X_test": d["X_all"], "mean": d["mean"], "std": d["std"]}
    X_train, X_val, _, X_all = prepare(data, feat, norm)
    model = load_model(kind, pt, device, args.width, args.latent)
    if kind == "simclr":
        bank = embed(model, X_train, device)
        return (knn_scores(bank, embed(model, X_val, device), args.k),
                knn_scores(bank, embed(model, X_all, device), args.k))
    return ae_scores(model, X_val, device), ae_scores(model, X_all, device)

FEATURES = {"RMS": lambda X: np.sqrt((X ** 2).mean(axis=1)),
            "kurtosis": lambda X: kurtosis(X, axis=1, fisher=False)}

def timeline(s_val, s_all, d, args):
    per_file = int(d["windows_per_file"])
    hours, split = d["file_hours"], d["file_split"]
    thr = np.percentile(s_val, 99)
    w = s_all.reshape(-1, per_file)
    frac = (w > thr).mean(axis=1)
    anom = (w > thr).sum(axis=1) >= args.min_windows

    rest = np.where(split == "rest")[0]
    a = anom[rest].astype(int)
    window_sum = np.convolve(a, np.ones(args.alarm_n, dtype=int))[: len(a)]
    alarm_rest = window_sum >= args.alarm_k
    alarm = np.zeros(len(hours), bool)
    alarm[rest] = alarm_rest

    end = hours[-1]
    on = np.where(alarm_rest)[0]
    first = rest[on[0]] if len(on) else None
    tail = np.cumsum(alarm_rest[::-1])[::-1] / np.arange(len(alarm_rest), 0, -1)
    stable_idx = np.where(alarm_rest & (tail >= args.stable_frac))[0]
    stable = rest[stable_idx[0]] if len(stable_idx) else None

    early = rest[rest <= args.healthy_end]
    episodes = int(np.sum(np.diff(np.r_[0, alarm[early].astype(int)]) == 1))
    metrics = {"threshold": thr,
               "first_alarm_h": hours[first] if first is not None else np.nan,
               "first_alarm_before_end_h": end - hours[first] if first is not None else np.nan,
               "stable_alarm_h": hours[stable] if stable is not None else np.nan,
               "stable_alarm_before_end_h": end - hours[stable] if stable is not None else np.nan,
               "early_anomalous_files": float(anom[early].mean()),
               "early_alarm_episodes": episodes,
               "early_files": f"{early[0]}-{early[-1]} ({hours[early[0]]:.1f}-{hours[early[-1]]:.1f} h)"}
    files = pd.DataFrame({"file": d["file_names"], "hours": hours, "split": split,
                          "score_ratio": np.median(w, axis=1) / thr, "frac_windows": frac,
                          "file_anomalous": anom, "alarm": alarm})
    return metrics, files

def plot(files, metrics, d, args, path):
    methods = list(dict.fromkeys(files["method"]))
    hours, split = d["file_hours"], d["file_split"]
    fig, axes = plt.subplots(len(methods), 1, figsize=(11, 1.9 * len(methods) + 0.6),
                             sharex=True, dpi=150, squeeze=False)
    trained_end = hours[split != "rest"].max()
    for ax, m in zip(axes[:, 0], methods):
        ax.axvspan(0, trained_end, color="#EDEDED", lw=0)
        ax.axvspan(trained_end, hours[args.healthy_end], color="#F6F6F6", lw=0)
        ax.axhline(1, color="#888888", lw=0.8, ls="--")
        for seed, g in files[files["method"] == m].groupby("seed"):
            ax.plot(g["hours"], g["score_ratio"].clip(lower=1e-2), lw=0.9, color="#2F6FB0", alpha=0.75)
            r = metrics[(metrics["method"] == m) & (metrics["seed"] == seed)].iloc[0]
            if np.isfinite(r["stable_alarm_h"]):
                ax.axvline(r["stable_alarm_h"], color="#C0392B", lw=0.9, alpha=0.8)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("score /\nthreshold", fontsize=8)
        ax.set_title(m, loc="left", fontsize=9)
        ax.grid(color="#E5E5E5", lw=0.5)
        ax.tick_params(labelsize=8)
    axes[-1, 0].set_xlabel("hours since first file")
    fig.suptitle("IMS test 2, bearing 1: median window score per file (dark gray = train/val, light gray = "
                 "assumed healthy, red = stable alarm per seed)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs=3, action="append", default=[], metavar=("LABEL", "KIND", "DIR"),
                   help="e.g. --run 'Conv AE' conv results_ims/conv_ae_global (KIND: simclr conv dense lstm)")
    p.add_argument("--data", default=os.path.join(DATA_DIR, "ims_T2.npz"))
    p.add_argument("--norm", choices=["global", "window"], default="global")
    p.add_argument("--min_windows", type=int, default=3, help="anomalous windows (of 10) for an anomalous file")
    p.add_argument("--alarm_k", type=int, default=3)
    p.add_argument("--alarm_n", type=int, default=5)
    p.add_argument("--stable_frac", type=float, default=0.9)
    p.add_argument("--healthy_end", type=int, default=394, help="last file index assumed healthy")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--latent", type=int, default=64)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(False)
    d = np.load(args.data)
    print(f"{len(d['file_hours'])} files, last at {d['file_hours'][-1]:.1f} h | file anomalous if >= "
          f"{args.min_windows}/{int(d['windows_per_file'])} windows | alarm if >= {args.alarm_k} of "
          f"{args.alarm_n} files")

    detectors = [(name, -1, lambda f=f: (f(d["X_val"]), f(d["X_all"]))) for name, f in FEATURES.items()]
    for label, kind, folder in args.run:
        pts = sorted(glob.glob(os.path.join(folder, "T2_seed*.pt")))
        if not pts:
            raise SystemExit(f"no T2_seed*.pt in {folder}")
        for pt in pts:
            seed = int(re.search(r"seed(\d+)\.pt$", pt).group(1))
            detectors.append((label, seed, lambda kind=kind, pt=pt: model_scores(kind, pt, d, args.norm, device, args)))

    rows, all_files = [], []
    for name, seed, get in detectors:
        s_val, s_all = get()
        m, files = timeline(np.asarray(s_val), np.asarray(s_all), d, args)
        rows.append({"method": name, "seed": seed, **m})
        all_files.append(files.assign(method=name, seed=seed))
        fmt = lambda v: f"{v:6.1f} h" if np.isfinite(v) else "  never"
        print(f"{name:22} seed {seed:2}  first alarm {fmt(m['first_alarm_before_end_h'])} before end | "
              f"stable alarm {fmt(m['stable_alarm_before_end_h'])} before end (at {fmt(m['stable_alarm_h'])}) | "
              f"early life: {m['early_anomalous_files']:.3f} files anomalous, {m['early_alarm_episodes']} alarms")

    metrics = pd.DataFrame(rows)
    files = pd.concat(all_files, ignore_index=True)
    metrics.to_csv(os.path.join(args.out, "ims_timeline.csv"), index=False)
    files.to_csv(os.path.join(args.out, "ims_timeline_files.csv"), index=False)

    def spread(g, c):
        v = g[c].astype(float)
        if len(v) == 1:
            return f"{v.iloc[0]:.3g}"
        return f"{v.mean():.3g} +/- {v.std():.2g} [{v.min():.3g}, {v.max():.3g}]"

    cols = {"first_alarm_before_end_h": "first alarm, h before end",
            "stable_alarm_before_end_h": "stable alarm, h before end",
            "early_anomalous_files": "early anomalous files",
            "early_alarm_episodes": "early alarms"}
    summary = pd.DataFrame({name: {"runs": len(g), **{label: spread(g, c) for c, label in cols.items()}}
                            for name, g in metrics.groupby("method", sort=False)}).T
    summary.to_csv(os.path.join(args.out, "ims_timeline_summary.csv"))
    print(f"\nearly-life files: {rows[0]['early_files']} | mean +/- std [min, max] over seeds\n")
    print(summary.to_string())
    png = os.path.join(args.out, "fig_ims_timeline.png")
    plot(files, metrics, d, args, png)
    print(f"\nsaved ims_timeline.csv, ims_timeline_summary.csv, ims_timeline_files.csv and {png}")

if __name__ == "__main__":
    main()