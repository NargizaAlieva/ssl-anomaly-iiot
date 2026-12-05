import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--root", default="results/cwru")
p.add_argument("--scenarios", nargs="+", default=["S1", "S2", "LOLO0", "LOLO3"])
p.add_argument("--out", default="results/figures/fig_convergence.png")
args = p.parse_args()

runs = [("SimCLR", "simclr_global", "#1f77b4"), ("Conv1D AE (window)", "conv_ae_window", "#ff7f0e")]
fig, axes = plt.subplots(1, len(args.scenarios), figsize=(3.2 * len(args.scenarios), 3.0), sharey=True)
for ax, sc in zip(axes, args.scenarios):
    for label, folder, color in runs:
        for seed in range(3):
            d = os.path.join(args.root, folder)
            h = pd.read_csv(os.path.join(d, f"{sc}_seed{seed}_history.csv"))
            s = pd.read_csv(os.path.join(d, f"summary_seed{seed}.csv"))
            conv = int(s.loc[s.scenario == sc, "convergence_epoch"].iloc[0])
            ax.plot(h.epoch, h.mon_auc, color=color, lw=1.2, alpha=0.8, label=label if seed == 0 else None)
            ax.axvline(conv, color=color, lw=0.8, ls="--", alpha=0.6)
    ax.set_title(sc)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("monitoring AUC")
axes[0].legend(loc="lower right", fontsize=8)
fig.suptitle("Monitoring AUC per epoch (3 seeds each); dashed: convergence epoch", fontsize=10)
fig.tight_layout()
os.makedirs(os.path.dirname(args.out), exist_ok=True)
fig.savefig(args.out, dpi=200)
print("saved", args.out)
