import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis

sys.path.insert(0, os.path.join("src", "data"))
from download_ims import find_test_dir, list_files, read_file

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join("data", "raw", "ims"))
    p.add_argument("--test", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--n_ref", type=int, default=250, help="first files taken as the healthy reference")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test_dir = find_test_dir(args.root, args.test)
    if test_dir is None:
        raise SystemExit(f"test {args.test} not found under {args.root}: run src/data/download_ims.py first")
    df = list_files(test_dir)
    print(f"{len(df)} files in {test_dir}, {df.hours.iloc[-1]:.1f} h")

    rms, kur = [], []
    for f in df.file:
        x = read_file(os.path.join(test_dir, f))
        rms.append(np.sqrt((x ** 2).mean(axis=0)))
        kur.append(kurtosis(x, axis=0, fisher=False))
    rms, kur = np.array(rms), np.array(kur)
    n, n_ch = rms.shape
    ref = rms[: args.n_ref].mean(axis=0)

    print("\n1. RMS growth per channel (mean of the first files -> mean of the last 2%, live files only)")
    live = rms.max(axis=1) > 0.1 * ref.min()
    growth = []
    for c in range(n_ch):
        end = rms[live][-max(1, n // 50):, c].mean()
        growth.append(end / ref[c])
        print(f"   channel {c}: {ref[c]:.4f} -> {end:.4f}  (x{growth[-1]:.1f})")
    worst = int(np.argmax(growth))
    print(f"   -> largest growth: channel {worst}")

    dead = np.where(~live)[0]
    print(f"\n2. files with almost no signal (RMS < 10% of reference on every channel): "
          f"{[df.file[i] for i in dead] if len(dead) else 'none'}")

    c = worst
    print(f"\n3. healthy period, channel {c} "
          f"(reference = first {args.n_ref} files, {df.hours[args.n_ref - 1]:.1f} h)")
    for k in (1.1, 1.2, 1.5):
        hit = np.where(live & (rms[:, c] > k * ref[c]))[0]
        print(f"   first file with RMS > {k} x reference: "
              f"{f'{df.hours[hit[0]]:.1f} h (file {hit[0]})' if len(hit) else 'never'}")

    feats = pd.DataFrame({"file": df.file, "hours": df.hours, "live": live})
    for ch in range(n_ch):
        feats[f"rms_{ch}"], feats[f"kurt_{ch}"] = rms[:, ch], kur[:, ch]
    csv = os.path.join(args.out, f"ims_test{args.test}_features.csv")
    feats.to_csv(csv, index=False)

    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, dpi=150)
    for ch in range(n_ch):
        ax[0].plot(df.hours[live], rms[live, ch], lw=0.8, label=f"channel {ch}")
        ax[1].plot(df.hours[live], kur[live, ch], lw=0.8)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("RMS (log)")
    ax[1].set_ylabel("kurtosis")
    ax[1].set_xlabel("hours since first file")
    ax[0].legend(ncol=n_ch, fontsize=8, frameon=False)
    for a in ax:
        a.grid(color="#E5E5E5", lw=0.6)
    ax[0].set_title(f"IMS test {args.test}: RMS and kurtosis of every 1 s snapshot", loc="left", fontsize=10)
    fig.tight_layout()
    png = os.path.join(args.out, f"ims_test{args.test}_overview.png")
    fig.savefig(png)
    print(f"\nsaved {png} and {csv}")

if __name__ == "__main__":
    main()