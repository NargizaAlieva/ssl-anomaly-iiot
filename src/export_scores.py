import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch

from metrics import evaluate
from models.simclr import SimCLR
from train_ae import DATA_DIR, MODELS, prepare, scores as ae_scores
from train_simclr import embed, knn_scores


def load_model(kind, path, device, width, latent):
    model = SimCLR(width) if kind == "simclr" else MODELS[kind](latent=latent)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="folder with <scenario>_seed<seed>.pt files")
    p.add_argument("--model", choices=["simclr", "conv", "dense", "lstm"], required=True)
    p.add_argument("--norm", choices=["global", "window"], required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--latent", type=int, default=64)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for pt in sorted(glob.glob(os.path.join(args.dir, "*_seed*.pt"))):
        name, seed = re.match(r"(\w+)_seed(\d+)\.pt$", os.path.basename(pt)).groups()
        d = np.load(os.path.join(DATA_DIR, f"cwru_{name}.npz"))
        X_train, X_val, _, X_test = prepare(d, "conv" if args.model == "simclr" else args.model, args.norm)
        model = load_model(args.model, pt, device, args.width, args.latent)

        if args.model == "simclr":
            bank = embed(model, X_train, device)          # "memory of normal"
            s_val = knn_scores(bank, embed(model, X_val, device), args.k)
            s_test = knn_scores(bank, embed(model, X_test, device), args.k)
        else:
            s_val = ae_scores(model, X_val, device)
            s_test = ae_scores(model, X_test, device)

        res = evaluate(s_val, s_test, d["y_test"])
        np.savez(os.path.join(args.dir, f"scores_{name}_seed{seed}.npz"),
                 s_val=s_val, s_test=s_test, y_test=d["y_test"], meta_test=d["meta_test"],
                 threshold=np.percentile(s_val, 99))

        summary = pd.read_csv(os.path.join(args.dir, f"summary_seed{seed}.csv"))
        saved = summary[summary["scenario"] == name].iloc[0]
        ok = all(abs(res[m] - saved[m]) < 0.01 for m in ("auc", "far", "tpr"))
        print(f"{name:6} seed {seed}  AUC {res['auc']:.3f}  FAR {res['far']:.3f}  TPR {res['tpr']:.3f}  "
              f"| saved FAR {saved['far']:.3f}  {'OK' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()