import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from export_scores import load_model
from train_ae import DATA_DIR, prepare, scores as ae_scores
from train_simclr import embed, knn_scores

def window_scores(kind, model, X_train, X_val, X_test, device, k):
    if kind == "simclr":
        bank = embed(model, X_train, device)
        return (knn_scores(bank, embed(model, X_val, device), k),
                knn_scores(bank, embed(model, X_test, device), k))
    return ae_scores(model, X_val, device), ae_scores(model, X_test, device)

def to_clips(s_test, meta, s_val):
    df = pd.DataFrame({"file": meta[:, 0], "label": meta[:, 2], "score": s_test})
    clips = df.groupby("file", sort=False).agg(score=("score", "mean"), label=("label", "first"),
                                               windows=("score", "size"))
    w = int(clips["windows"].mode()[0])
    if len(s_val) % w:
        raise SystemExit(f"validation windows ({len(s_val)}) are not a multiple of {w} per clip")
    return clips, np.asarray(s_val).reshape(-1, w).mean(axis=1), w

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="folder with <B|G><sec><S|T>_seed<seed>.pt files (B bearing, G gearbox)")    
    p.add_argument("--model", choices=["simclr", "conv", "dense", "lstm"], required=True)
    p.add_argument("--norm", choices=["global", "window"], required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--latent", type=int, default=64)
    p.add_argument("--max_fpr", type=float, default=0.1)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_grad_enabled(False)
    feat = "conv" if args.model == "simclr" else args.model

    rows = []
    for pt in sorted(glob.glob(os.path.join(args.dir, "[BG]*_seed*.pt"))):
        name, seed = re.match(r"([BG]\d+[ST])_seed(\d+)\.pt$", os.path.basename(pt)).groups()
        model = load_model(args.model, pt, device, args.width, args.latent)
        for dom in ("S", "T"):
            test_name = name[:-1] + dom
            d = np.load(os.path.join(DATA_DIR, f"dcase_{test_name}.npz"))
            X_train, X_val, _, X_test = prepare(d, feat, args.norm)
            s_val, s_test = window_scores(args.model, model, X_train, X_val, X_test, device, args.k)

            clips, val_clips, w = to_clips(np.asarray(s_test), d["meta_test"], s_val)
            y = (clips["label"] == "anomaly").to_numpy().astype(int)
            s = clips["score"].to_numpy()
            thr = np.percentile(val_clips, 99)
            res = {"model_file": name, "test": test_name, "seed": int(seed),
                   "window_auc": roc_auc_score(d["y_test"], s_test),
                   "clip_auc": roc_auc_score(y, s),
                   "clip_pauc": roc_auc_score(y, s, max_fpr=args.max_fpr),
                   "clip_far": float((s[y == 0] > thr).mean()),
                   "clip_tpr": float((s[y == 1] > thr).mean()),
                   "clips": len(s), "val_clips": len(val_clips)}
            rows.append(res)
            np.savez(os.path.join(args.dir, f"clipscores_{name}_on_{test_name}_seed{seed}.npz"),
                     clip_scores=s, clip_labels=y, files=clips.index.to_numpy(),
                     val_clip_scores=val_clips, threshold=thr)
            check = "  <- should match training output" if test_name == name else ""
            print(f"model {name} on {test_name}  window AUC {res['window_auc']:.3f} | clip AUC "
                  f"{res['clip_auc']:.3f}  pAUC {res['clip_pauc']:.3f}  FAR {res['clip_far']:.3f}  "
                  f"TPR {res['clip_tpr']:.3f}  ({res['clips']} clips x {w} windows){check}")

    out = os.path.join(args.dir, "clip_results.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("saved", out)

if __name__ == "__main__":
    main()