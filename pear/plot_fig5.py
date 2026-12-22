"""Fig. 5 of the paper (Figures/knapsack_mse_vsj.pdf) from the records of prediction_decision.py.

    python prediction_decision.py > fig5.tsv
    python plot_fig5.py fig5.tsv knapsack_mse_vsj.pdf

Each seed of the arms mse and adaptive is one marker (the marker shape gives the seed); the diamond is the mean over
the seeds. Needs matplotlib.
"""

from __future__ import annotations

import argparse
import statistics

ARMS = (("mse", "MSE", "#7861a5"), ("adaptive", "VSJ", "#007f86"))
MARKERS = ("o", "s", "^", "v", "P", "X", "<", ">", "p", "h")  # seeds 0-9


def read(path):
    """{arm: {seed: (mse, regret)}} from the per-seed records."""
    points = {}
    for line in open(path):
        f = line.split()
        if len(f) < 4 or not f[1].isdigit():
            continue
        points.setdefault(f[0], {})[int(f[1])] = (float(f[2]), float(f[3]))
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("records", help="stdout of prediction_decision.py")
    parser.add_argument("pdf", help="figure to write")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = read(args.records)
    fig = plt.figure(figsize=(313.92 / 72, 231.12 / 72))
    ax = fig.add_axes((40.434 / 313.92, 37.622 / 231.12, 266.286 / 313.92, 186.298 / 231.12))
    for arm, label, colour in ARMS:
        seeds = sorted(points[arm])
        for seed in seeds:
            x, y = points[arm][seed]
            ax.plot(x, y, MARKERS[seed % len(MARKERS)], ms=5.5, color=colour, alpha=0.65, mec=colour, mew=0.4)
        mx = statistics.mean(points[arm][s][0] for s in seeds)
        my = statistics.mean(points[arm][s][1] for s in seeds)
        ax.plot(mx, my, "D", ms=8, color=colour, mec="white", mew=0.8, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Validation MSE (log scale)", fontsize=8.5)
    ax.set_ylabel("Validation regret (%)", fontsize=8.5)
    ax.tick_params(labelsize=8, which="both")
    ax.grid(axis="y", color="#e2e8f0", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(args.pdf)


if __name__ == "__main__":
    main()
