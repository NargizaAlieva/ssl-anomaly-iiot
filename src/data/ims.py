import argparse
import os

import numpy as np

from download_ims import find_test_dir, list_files, read_file

WIN = 2048
OUT_DIR = os.path.join("data", "processed")
FAILED_CHANNEL = {1: 4, 2: 0, 3: 2}

def windows(x, step):
    n = (len(x) - WIN) // step + 1
    return x[np.arange(WIN)[None, :] + step * np.arange(n)[:, None]]

def stack(signals, idx, step):
    return np.concatenate([windows(signals[i], step) for i in idx]).astype(np.float32)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.path.join("data", "raw", "ims"))
    p.add_argument("--test", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--channel", type=int, default=None, help="default: the failed bearing from the readme")
    p.add_argument("--n_train", type=int, default=200)
    p.add_argument("--n_val", type=int, default=50)
    p.add_argument("--train_step", type=int, default=512)
    p.add_argument("--anomaly_frac", type=float, default=0.10, help="pseudo-label share at the end")
    args = p.parse_args()
    ch = FAILED_CHANNEL[args.test] if args.channel is None else args.channel

    test_dir = find_test_dir(args.root, args.test)
    if test_dir is None:
        raise SystemExit(f"test {args.test} not found under {args.root}: run src/data/download_ims.py first")
    df = list_files(test_dir)
    signals = np.stack([read_file(os.path.join(test_dir, f))[:, ch] for f in df.file])

    rms = np.sqrt((signals ** 2).mean(axis=1))
    live = rms > 0.1 * np.median(rms[: args.n_train])
    dropped = df.file[~live].tolist()
    df, signals = df[live].reset_index(drop=True), signals[live]
    n = len(df)

    train = np.arange(args.n_train)
    val = np.arange(args.n_train, args.n_train + args.n_val)
    rest = np.arange(args.n_train + args.n_val, n)
    file_label = (np.arange(n) >= n - int(round(args.anomaly_frac * n))).astype(np.int64)

    X_train = stack(signals, train, args.train_step)
    X_val = stack(signals, val, args.train_step)
    X_all = stack(signals, np.arange(n), WIN)
    per_file = X_all.shape[0] // n
    file_of_window = np.repeat(np.arange(n), per_file)
    test_rows = np.isin(file_of_window, rest)

    mon_rows = np.isin(file_of_window, val) | (file_label[file_of_window] == 1)
    split = np.full(n, "rest")
    split[train], split[val] = "train", "val"
    meta = np.column_stack([df.file.to_numpy()[file_of_window],
                            df.hours.round(4).astype(str).to_numpy()[file_of_window],
                            np.where(file_label[file_of_window] == 1, "anomaly", "normal"),
                            split[file_of_window]]).astype(str)

    name = f"T{args.test}"
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"ims_{name}.npz")
    np.savez(path, X_train=X_train, X_val=X_val,
             X_val_mon=X_all[mon_rows], y_val_mon=file_label[file_of_window][mon_rows],
             X_test=X_all[test_rows], y_test=file_label[file_of_window][test_rows], meta_test=meta[test_rows],
             X_all=X_all, meta_all=meta, file_hours=df.hours.to_numpy(),
             file_names=df.file.to_numpy().astype(str),
             file_split=split, windows_per_file=per_file, channel=ch,
             mean=float(X_train.mean()), std=float(X_train.std()))

    h = df.hours
    print(f"IMS test {args.test}, channel {ch}: {n} live files ({h.iloc[-1]:.1f} h), "
          f"dropped {dropped or 'none'}")
    print(f"train {len(train)} files (0-{h[train[-1]]:.1f} h) -> {len(X_train)} windows "
          f"(step {args.train_step})")
    print(f"val   {len(val)} files ({h[val[0]]:.1f}-{h[val[-1]]:.1f} h) -> {len(X_val)} windows")
    print(f"rest  {len(rest)} files ({h[rest[0]]:.1f}-{h.iloc[-1]:.1f} h) -> {int(test_rows.sum())} windows "
          f"({per_file} per file)")
    print(f"pseudo-anomaly files: last {int(file_label.sum())} (from {h[np.argmax(file_label)]:.1f} h) | "
          f"monitor {int(mon_rows.sum())} windows")
    print(f"saved {path} ({os.path.getsize(path) / 1e6:.0f} MB)")

if __name__ == "__main__":
    main()