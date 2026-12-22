"""Fig. 4 of the paper: (a) Figures/knapsack_weighting_test.pdf, (b) knapsack_temperature_test.pdf and
(c) knapsack_equal_steps_test.pdf.

    python plot_fig4.py RECORDS EQUAL_STEP OUTDIR

RECORDS holds one test regret (%) per line, `arm TAB seed TAB regret`, for the arms adaptive (mu = 0.01),
adaptive_mu0.001, adaptive_mu0.1, adaptive_mu1, adaptive_mu10, dxpp, shuffled and zero of weight_ablation.py and the
arm strict of run_knapsack.sh. EQUAL_STEP is the stdout of equal_step.py. Needs matplotlib.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

INK, EDGE, PAIR = "#253346", "#a3acb7", "#87939f"
BLUE, GREEN, ORANGE, BROWN, SLATE, RED = "#0072b2", "#009e73", "#d55e00", "#8a7b63", "#596779", "#c23b3b"
MARKERS = ("o", "s", "^", "v", "P", "X", "<", ">", "p", "h")  # seeds 0-9
PANEL_A = (("adaptive", "VSJ\n($\\mu=10^{-2}$)", BLUE), ("dxpp", "dXPP", GREEN), ("strict", "Strict VSJ", SLATE),
           ("shuffled", "Shuffled", ORANGE), ("zero", "No weights\n($\\Omega=0$)", BROWN))
PANEL_B = (("adaptive_mu0.001", 1e-3), ("adaptive", 1e-2), ("adaptive_mu0.1", 1e-1), ("adaptive_mu1", 1.0),
           ("adaptive_mu10", 10.0))
STYLE = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": EDGE,
         "axes.labelcolor": INK, "axes.labelsize": 8.5, "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8,
         "ytick.labelsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "pdf.fonttype": 42}


def read(path):
    """{arm: {seed: regret}} from `arm seed regret` records; other lines are left out."""
    out = {}
    for line in open(path):
        f = line.split()
        if len(f) == 3 and f[1].isdigit():
            out.setdefault(f[0], {})[int(f[1])] = float(f[2])
    return out


def read_equal_step(path):
    """[(alpha, {method: (mean, std)})] from the table equal_step.py prints."""
    rows, names = [], None
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if f[0] == "alpha":
            names = f[1:]
        elif names and len(f) == len(names) + 1:
            cells = [tuple(float(x) for x in c.split("+-")) for c in f[1:]]
            rows.append((float(f[0]), dict(zip(names, cells))))
    return rows


def axes(plt, size):
    fig = plt.figure(figsize=(size[0] / 72, size[1] / 72))
    ax = fig.add_axes((size[2] / size[0], size[3] / size[1], 201.6 / size[0], 143.856 / size[1]))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def panel_a(plt, data, path):
    fig, ax = axes(plt, (224.6, 171.896, 21.56, 26.6))
    seeds = sorted(set.intersection(*(set(data[a]) for a, _, _ in PANEL_A)))
    for s in seeds:
        ax.plot(range(len(PANEL_A)), [data[a][s] for a, _, _ in PANEL_A], color=PAIR, lw=0.55, alpha=0.6, zorder=1)
    for i, (arm, _, colour) in enumerate(PANEL_A):
        for s in sorted(data[arm]):
            ax.plot(i - 0.12, data[arm][s], MARKERS[s % 10], ms=2.6, color=colour, mew=0, alpha=0.9, zorder=2)
        m, sd = mean_sd(list(data[arm].values()))
        ax.errorbar(i, m, yerr=sd, color=colour, lw=1.15, capsize=2.5, capthick=1.15, zorder=3)
        ax.plot(i, m, "D", ms=6, mfc="white", mec=colour, mew=1.15, zorder=4)
        ax.text(i, m + sd + 0.12, f"{m:.3f}", color=colour, fontsize=8.3, ha="center", va="bottom")
    ax.set_xticks(range(len(PANEL_A)), [label for _, label, _ in PANEL_A])
    ax.set_xlim(-0.5, len(PANEL_A) - 0.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Test regret (%)")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)


def panel_b(plt, data, path):
    fig, ax = axes(plt, (235.4, 175.821, 32.36, 27.525))
    xs = [mu for _, mu in PANEL_B]
    seeds = sorted(set.intersection(*(set(data[a]) for a, _ in PANEL_B)))
    for s in seeds:
        ax.plot(xs, [data[a][s] for a, _ in PANEL_B], color=PAIR, lw=0.55, alpha=0.6, zorder=1)
        for a, mu in PANEL_B:
            ax.plot(mu, data[a][s], MARKERS[s % 10], ms=2.6, color=BLUE, mew=0, alpha=0.9, zorder=2)
    stats = [mean_sd(list(data[a].values())) for a, _ in PANEL_B]
    ax.plot(xs, [m for m, _ in stats], color=BLUE, lw=1.15, zorder=3)
    for mu, (m, sd) in zip(xs, stats):
        ax.errorbar(mu, m, yerr=sd, color=BLUE, lw=1.15, capsize=2.5, capthick=1.15, zorder=3)
        ax.plot(mu, m, "D", ms=6, mfc="white", mec=BLUE, mew=1.15, zorder=4)
        ax.text(mu, m + sd + 0.04, f"{m:.3f}", color=BLUE, fontsize=8.3, ha="center", va="bottom")
    strict = statistics.mean(data["strict"].values())
    dxpp = statistics.mean(data["dxpp"].values())
    top = max(2.0, strict + 0.05)
    ax.axhline(strict, color=RED, lw=1.0, zorder=2)
    ax.text(xs[-1] * 1.4, strict - 0.03, f"Strict VSJ mean: {strict:.3f}%", color=RED, ha="right", va="top", fontsize=8)
    ax.axhline(dxpp, color=GREEN, lw=1.15, ls=(0, (4.6, 2.3)), zorder=2)
    ax.text(xs[-1] * 1.4, dxpp - 0.03, f"dXPP mean: {dxpp:.3f}%", color=GREEN, ha="right", va="top", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(xs[0] / 1.6, xs[-1] * 1.6)
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
    ax.set_xlabel("Bound temperature $\\mu$")
    ax.set_ylabel("Test regret (%)")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)


def panel_c(plt, rows, path):
    fig, ax = axes(plt, (235.4, 172.821, 32.36, 27.525))
    alphas = [a for a, _ in rows]
    for name, label, colour, style in (("PEAR", "PEAR", ORANGE, dict(ls=(0, (4.625, 2)), marker="o", mfc="white")),
                                       ("VSJ", "VSJ", BLUE, dict(ls="-", marker="s", mfc=BLUE))):
        m = [r[name][0] for _, r in rows]
        sd = [r[name][1] for _, r in rows]
        ax.fill_between(alphas, [a - b for a, b in zip(m, sd)], [a + b for a, b in zip(m, sd)], color=colour,
                        alpha=0.12, lw=0)
        ax.plot(alphas, m, color=colour, lw=1.25, ms=3.6, mec=colour, mew=0.9, label=label, **style)
    ax.set_xscale("symlog", linthresh=1e-4, linscale=1.0)
    ax.set_xlim(-0.2e-4, alphas[-1] * 1.25)
    ax.set_xticks([0, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
    ax.grid(axis="y", color="#e2e8f0", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Relative step $\\alpha$")
    ax.set_ylabel("Test regret (%)")
    ax.legend(loc="lower left", ncol=2, fontsize=8, frameon=True, edgecolor="#e2e8f0", handlelength=2.2, columnspacing=1.0)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("records", help="arm TAB seed TAB test regret (%%) per line")
    parser.add_argument("equal_step", help="stdout of equal_step.py")
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(STYLE)
    args.outdir.mkdir(parents=True, exist_ok=True)
    data = read(args.records)
    panel_a(plt, data, args.outdir / "knapsack_weighting_test.pdf")
    panel_b(plt, data, args.outdir / "knapsack_temperature_test.pdf")
    panel_c(plt, read_equal_step(args.equal_step), args.outdir / "knapsack_equal_steps_test.pdf")


if __name__ == "__main__":
    main()
