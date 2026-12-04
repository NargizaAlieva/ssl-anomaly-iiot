import argparse
import glob
import os
import re

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

WIN = 2048
FS = 12000
OUT_DIR = os.path.join("data", "processed")
PREFIX = {"bearing": "B", "gearbox": "G"}
NAME = re.compile(r"section_(\d+)_(source|target)_(train|test)_(normal|anomaly)_(\d+)")

def load(path):
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    g = np.gcd(FS, sr)
    return resample_poly(x, FS // g, sr // g).astype(np.float32)

def windows(x):
    n = (len(x) - WIN) // WIN + 1
    return x[:n * WIN].reshape(n, WIN)

def parse(path):
    m = NAME.search(os.path.basename(path))
    return {"section": int(m[1]), "domain": m[2], "split": m[3], "label": m[4]}

def stack(files):
    X, meta = [], []
    for f in files:
        w = windows(load(f))
        i = parse(f)
        X.append(w)
        meta += [(os.path.basename(f), i["domain"], i["label"], str(i["section"]))] * len(w)
    return np.concatenate(X), np.array(meta)

def build(files, machine, section, n_train, n_val, n_mon, rng):
    info = [(f, parse(f)) for f in files if parse(f)["section"] == section]
    pick = lambda **kw: sorted(f for f, i in info if all(i[k] == v for k, v in kw.items()))

    train_all = pick(domain="source", split="train")
    rng.shuffle(train_all)
    train_f, val_f = train_all[:n_train], train_all[n_train:n_train + n_val]

    src_n, src_a = pick(domain="source", split="test", label="normal"), pick(domain="source", split="test", label="anomaly")
    rng.shuffle(src_n)
    rng.shuffle(src_a)
    mon_f = src_n[:n_mon] + src_a[:n_mon]
    tests = {"S": src_n[n_mon:] + src_a[n_mon:],
             "T": pick(domain="target", split="test")}

    X_train, _ = stack(train_f)
    X_val, _ = stack(val_f)
    X_mon, m_mon = stack(mon_f)
    mean, std = float(X_train.mean()), float(X_train.std())

    for dom, test_f in tests.items():
        X_test, m_test = stack(test_f)
        y_test = (m_test[:, 2] == "anomaly").astype(np.int64)
        name = f"{PREFIX[machine]}{section}{dom}"
        np.savez(os.path.join(OUT_DIR, f"dcase_{name}.npz"), X_train=X_train, X_val=X_val,
                 X_val_mon=X_mon, y_val_mon=(m_mon[:, 2] == "anomaly").astype(np.int64),
                 X_test=X_test, y_test=y_test, meta_test=m_test, mean=mean, std=std)
        print(f"{name}: train {len(X_train)} ({len(train_f)} clips) | val {len(X_val)} ({len(val_f)} clips) | "
              f"monitor {len(X_mon)} | test {len(X_test)} = {int((y_test == 0).sum())} normal + "
              f"{int(y_test.sum())} anomaly ({len(test_f)} clips)")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--machine", choices=list(PREFIX), default="bearing")
    p.add_argument("--root", default=os.path.join("data", "raw", "dcase"))
    p.add_argument("--sections", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n_train", type=int, default=100, help="source normal clips for training (10 s each)")
    p.add_argument("--n_val", type=int, default=20, help="source normal clips for the threshold")
    p.add_argument("--n_mon", type=int, default=10, help="source test clips per class for monitoring")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.root, "**", "*.wav"), recursive=True))
    files = [f for f in files if NAME.search(os.path.basename(f))
             and args.machine in os.path.abspath(f).replace("\\", "/").split("/")]
    if not files:
        raise SystemExit(f"no DCASE .wav files for {args.machine} found under {args.root}")
    sr = sf.info(files[0]).samplerate
    print(f"{args.machine}: {len(files)} wav files, original rate {sr} Hz, resampled to {FS} Hz")
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for s in args.sections:
        build(files, args.machine, s, args.n_train, args.n_val, args.n_mon, rng)

if __name__ == "__main__":
    main()