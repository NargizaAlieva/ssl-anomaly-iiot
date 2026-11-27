import argparse
import glob
import os

import pandas as pd

SCENARIOS = ["S1", "S2", "S3", "LOLO0", "LOLO1", "LOLO2", "LOLO3"]
LOLO = ["LOLO0", "LOLO1", "LOLO2", "LOLO3"]
METRICS = ["auc", "far", "tpr", "convergence_epoch"]


def load(root):
    frames = []
    for path in sorted(glob.glob(os.path.join(root, "*", "summary_seed*.csv"))):
        df = pd.read_csv(path)
        df["method"] = os.path.basename(os.path.dirname(path))
        frames.append(df)
    if not frames:
        raise SystemExit(f"no summary_seed*.csv found under {root}")
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results_fixed")
    args = ap.parse_args()

    df = load(args.root)
    print("seeds per method:")
    for method, seeds in df.groupby("method")["seed"].unique().items():
        print(f"  {method:20} {sorted(seeds)}")

    long_rows = []
    for metric in METRICS:
        # one row per (method, seed), one column per scenario
        per_seed = df.pivot_table(index=["method", "seed"], columns="scenario", values=metric)
        per_seed = per_seed.reindex(columns=SCENARIOS)
        per_seed["LOLO_mean"] = per_seed[LOLO].mean(axis=1, skipna=False)

        grouped = per_seed.groupby(level="method")
        mean, std, n = grouped.mean(), grouped.std().fillna(0.0), grouped.count()

        digits = 1 if metric == "convergence_epoch" else 3
        table = mean.round(digits).astype(str) + " ± " + std.round(digits).astype(str)
        print(f"\n=== {metric.upper()} (mean ± std over seeds) ===")
        print(table.to_string())

        for method in mean.index:
            for col in mean.columns:
                long_rows.append({"method": method, "metric": metric, "scenario": col,
                                  "mean": mean.loc[method, col], "std": std.loc[method, col],
                                  "n_seeds": int(n.loc[method, col])})

    out = os.path.join(args.root, "summary_all_seeds.csv")
    pd.DataFrame(long_rows).to_csv(out, index=False)
    print("\nsaved", out)


if __name__ == "__main__":
    main()