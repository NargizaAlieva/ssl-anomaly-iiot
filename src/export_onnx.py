import argparse
import os
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from models.simclr import SimCLR
from train_ae import DATA_DIR, prepare
from train_simclr import embed, knn_scores


class Encoder(torch.nn.Module):

    def __init__(self, simclr):
        super().__init__()
        self.encoder = simclr.encoder

    def forward(self, x):
        return F.normalize(self.encoder(x), dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pt", required=True, help="trained SimCLR weights, e.g. S3_seed1.pt")
    p.add_argument("--scenario", default="S3", help="scenario the model was trained on")
    p.add_argument("--out", default="deploy")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--width", type=int, default=64)
    args = p.parse_args()
    torch.set_grad_enabled(False)

    d = np.load(os.path.join(DATA_DIR, f"cwru_{args.scenario}.npz"))
    X_train, X_val, _, X_test = prepare(d, "conv", "global")

    model = SimCLR(args.width)
    model.load_state_dict(torch.load(args.pt, map_location="cpu"))
    model.eval()
    enc = Encoder(model).eval()

    os.makedirs(args.out, exist_ok=True)
    onnx_path = os.path.join(args.out, "encoder.onnx")
    torch.onnx.export(enc, (X_val[:1],), onnx_path, input_names=["window"], output_names=["embedding"],
                      dynamic_axes={"window": {0: "batch"}, "embedding": {0: "batch"}}, verbose=False)

    bank = embed(model, X_train, "cpu")
    s_val = knn_scores(bank, embed(model, X_val, "cpu"), args.k)
    threshold = float(np.percentile(s_val, 99))
    np.savez(os.path.join(args.out, "bundle.npz"), bank=bank.numpy(), threshold=threshold,
             mean=float(d["mean"]), std=float(d["std"]), k=args.k)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    x = X_test[:256]
    e_torch = enc(x)
    e_onnx = torch.from_numpy(sess.run(None, {"window": x.numpy()})[0])
    s_torch = knn_scores(bank, e_torch, args.k)
    s_onnx = knn_scores(bank, e_onnx, args.k)
    same_alarm = np.mean((s_torch > threshold) == (s_onnx > threshold))
    print(f"max embedding difference : {(e_torch - e_onnx).abs().max().item():.2e}")
    print(f"max score difference     : {np.abs(s_torch - s_onnx).max():.2e}")
    print(f"same alarm decision      : {same_alarm * 100:.1f}% of {len(x)} test windows")

    one = X_test[:1].numpy()
    bank_np = bank.numpy()
    times = []
    for i in range(220):
        t0 = time.perf_counter()
        e = sess.run(None, {"window": one})[0]
        np.sort(bank_np @ e[0])[-args.k:]
        if i >= 20:
            times.append((time.perf_counter() - t0) * 1000)
    print(f"inference per window     : median {np.median(times):.1f} ms, "
          f"95th percentile {np.percentile(times, 95):.1f} ms (window = 171 ms)")
    size = sum(os.path.getsize(f) for f in (onnx_path, onnx_path + ".data") if os.path.exists(f))
    print(f"threshold {threshold:.4f} | bank {tuple(bank.shape)} | "
          f"encoder {size / 1e6:.1f} MB | saved to {args.out}/")


if __name__ == "__main__":
    main()