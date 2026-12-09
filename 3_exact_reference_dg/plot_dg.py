"""
plot_dg.py
==========
Plots the DG results written by dg_one_solute.py in the style of the paper's
figures (Subraveti et al., 2023), and compares them with the workbook data.

Reads <data>/<run>.npz (default folder: data_dg) for the eight workbook runs:
  train_c1_exp1..3, train_c2_exp1..3, test_c1, test_c2
Generate them first with:
  python dg_one_solute.py --xlsx "training data for PINN.xlsx" --run all

Figures
-------
  fig2_dg.png          like paper Fig. 2(a,b), DG elution curves only
  fig2_compare.png     Fig. 2(a,b) layout, workbook (red) vs DG (blue dashed)
  fig3a4a_compare.png  like paper Fig. 3(a)/4(a): test runs, workbook ("ED model")
                       vs DG, same colours and line styles as the paper
                       (red solid vs blue dashed)
  fig3b4b_dg.png       like paper Fig. 3(b)/4(b): normalized spatiotemporal
                       field c/c0 over (z/L, t/T) from DG, parula-like colormap

Usage
-----
  python plot_dg.py [--data data_dg] [--out figs]

Requires numpy, matplotlib.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Paper-like style (same settings as plot_workbook.py)
# ---------------------------------------------------------------------------
RED = (0.85, 0.0, 0.0)
BLUE = (0.10, 0.20, 0.90)
DASHDOT = (0, (7, 2, 1.5, 2))
DASHED = (0, (4, 2.5))
PANEL = (3.3, 2.55)

# Approximation of MATLAB's "parula" colormap used in the paper's contour plots
PARULA = LinearSegmentedColormap.from_list("parula_like", [
    (0.000, (0.208, 0.166, 0.529)),
    (0.125, (0.012, 0.388, 0.882)),
    (0.250, (0.078, 0.522, 0.828)),
    (0.375, (0.024, 0.637, 0.789)),
    (0.500, (0.071, 0.714, 0.686)),
    (0.625, (0.392, 0.750, 0.474)),
    (0.750, (0.718, 0.741, 0.325)),
    (0.875, (0.976, 0.749, 0.204)),
    (1.000, (0.976, 0.983, 0.054)),
])


def paper_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth": 1.1,
        "legend.fontsize": 7,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": "black",
        "legend.framealpha": 1.0,
        "mathtext.default": "regular",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def format_axes(ax, comp, ymax):
    ax.set_xlim(0, 600)
    ax.set_xticks(np.arange(0, 601, 100))
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax + 1e-9, 0.5))
    ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"concentration c$_{comp}$ (mg/mL)")


def panel_tag(ax, tag, y=-0.30):
    ax.text(0.5, y, tag, transform=ax.transAxes, ha="center", va="top", fontsize=9)


def load(data, name):
    path = os.path.join(data, f"{name}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - run dg_one_solute.py --run all first")
    return np.load(path)


TRAIN = {1: ["train_c1_exp1", "train_c1_exp2", "train_c1_exp3"],
         2: ["train_c2_exp1", "train_c2_exp2", "train_c2_exp3"]}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig2_dg(data, out):
    """Paper Fig. 2(a,b) layout with the DG outlet curves."""
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL[0] + 0.5, PANEL[1]))
    for ax, comp, ls, ymax, tag in [(axes[0], 1, "-", 3.0, "(a)"),
                                    (axes[1], 2, DASHDOT, 3.5, "(b)")]:
        for name in TRAIN[comp]:
            d = load(data, name)
            ax.plot(d["t"], d["c_out"], color=RED, linestyle=ls)
        format_axes(ax, comp, ymax)
        panel_tag(ax, tag)
    fig.subplots_adjust(wspace=0.35)
    path = os.path.join(out, "fig2_dg.png"); fig.savefig(path); plt.close(fig)
    print("saved", path)


def fig2_compare(data, out):
    """Fig. 2(a,b) layout: workbook (red) vs DG (blue dashed), training runs."""
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL[0] + 0.5, PANEL[1]))
    for ax, comp, ls, ymax, tag in [(axes[0], 1, "-", 3.0, "(a)"),
                                    (axes[1], 2, DASHDOT, 3.5, "(b)")]:
        for i, name in enumerate(TRAIN[comp]):
            d = load(data, name)
            if "c_out_workbook" in d.files:
                ax.plot(d["t"], d["c_out_workbook"], color=RED, linestyle=ls,
                        label="Workbook (paper)" if i == 0 else None)
            ax.plot(d["t"], d["c_out"], color=BLUE, linestyle=DASHED,
                    label="DG (this work)" if i == 0 else None)
        format_axes(ax, comp, ymax)
        ax.legend(loc="upper right")
        panel_tag(ax, tag)
    fig.subplots_adjust(wspace=0.35)
    path = os.path.join(out, "fig2_compare.png"); fig.savefig(path); plt.close(fig)
    print("saved", path)


def fig3a4a_compare(data, out):
    """Paper Fig. 3(a)/4(a) style: test runs, workbook vs DG."""
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL[0] + 0.5, PANEL[1]))
    for ax, name, comp, ymax, tag in [(axes[0], "test_c1", 1, 3.0, "(a) component 1, tau = 50 s"),
                                      (axes[1], "test_c2", 2, 3.0, "(b) component 2, c$^0$ = 1.5 mg/mL")]:
        d = load(data, name)
        if "c_out_workbook" in d.files:
            ax.plot(d["t"], d["c_out_workbook"], color=RED, label="ED model (workbook)")
        ax.plot(d["t"], d["c_out"], color=BLUE, linestyle=DASHED, label="DG (this work)")
        format_axes(ax, comp, ymax)
        ax.legend(loc="upper right")
        panel_tag(ax, tag)
    fig.subplots_adjust(wspace=0.35)
    path = os.path.join(out, "fig3a4a_compare.png"); fig.savefig(path); plt.close(fig)
    print("saved", path)


def fig3b4b_dg(data, out):
    """Paper Fig. 3(b)/4(b) style: normalized field c/c0 over (z/L, t/T)."""
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL[0] + 1.0, PANEL[1] + 0.3))
    for ax, name, comp, tag in [(axes[0], "test_c1", 1, "(a) component 1, tau = 50 s"),
                                (axes[1], "test_c2", 2, "(b) component 2, c$^0$ = 1.5 mg/mL")]:
        d = load(data, name)
        c0 = float(np.max(d["c_in"]))
        zh = d["z"] / float(d["L"])
        th = d["t"] / float(d["t"][-1])
        field = np.clip(d["C"] / c0, 0.0, 1.0)
        im = ax.pcolormesh(zh, th, field, cmap=PARULA, vmin=0.0, vmax=1.0,
                           shading="gouraud", rasterized=True)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel("z (-)"); ax.set_ylabel("t (-)")
        cb = fig.colorbar(im, ax=ax, ticks=np.arange(0, 1.01, 0.1), fraction=0.06, pad=0.04)
        cb.ax.tick_params(direction="in", labelsize=7)
        cb.set_label(r"$\bar{c}_" + str(comp) + "$", rotation=0, labelpad=8)
        panel_tag(ax, tag, y=-0.26)
    fig.subplots_adjust(wspace=0.45)
    path = os.path.join(out, "fig3b4b_dg.png"); fig.savefig(path); plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dg", help="folder with the DG .npz files")
    ap.add_argument("--out", default="3_exact_reference_dg/figures", help="output folder")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paper_style()
    fig2_dg(a.data, a.out)
    fig2_compare(a.data, a.out)
    fig3a4a_compare(a.data, a.out)
    fig3b4b_dg(a.data, a.out)


if __name__ == "__main__":
    main()
