"""
plot_workbook.py
================
Plots the single-solute data published with Subraveti et al. (2023)
(the PANACHE workbook "training data for PINN.xlsx"), in the style of the
paper's figures:

  fig2_workbook.png    like paper Fig. 2(a,b): training elution curves
                       (a) component 1, Langmuir       -> solid red lines
                       (b) component 2, anti-Langmuir  -> dash-dot red lines
  fig3a4a_workbook.png like paper Fig. 3(a) and 4(a): elution curves of the
                       two test runs (the workbook's "ED model" curves)
  optional --inlet     also draws the injected pulses (thin grey lines)

Usage
-----
  python plot_workbook.py --xlsx "training data for PINN.xlsx" [--out figs] [--inlet]

Requires pandas, openpyxl, matplotlib.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paper-like style (MATLAB-style axes: box on, ticks inward on all sides)
# ---------------------------------------------------------------------------
RED = (0.85, 0.0, 0.0)          # ED-model / training curves
BLUE = (0.10, 0.20, 0.90)       # second curve in comparison plots
DASHDOT = (0, (7, 2, 1.5, 2))   # component 2 line style in Fig. 2(b)
PANEL = (3.3, 2.55)             # inches, one panel of a two-column figure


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


def panel_tag(ax, tag):
    ax.text(0.5, -0.30, tag, transform=ax.transAxes, ha="center", va="top", fontsize=9)


# ---------------------------------------------------------------------------
# Workbook reader
# ---------------------------------------------------------------------------
# name: (sheet, pandas header row, time col, c_in col, c_out col, component)
WORKBOOK_RUNS = {
    "train_c1_exp1": ("Training data - simulation", 2, 0, 1, 2, 1),   # tau = 96.5 s
    "train_c1_exp2": ("Training data - simulation", 2, 0, 3, 4, 1),   # tau = 21.2 s
    "train_c1_exp3": ("Training data - simulation", 2, 0, 5, 6, 1),   # tau = 44.3 s
    "train_c2_exp1": ("Training data - simulation", 2, 8, 9, 10, 2),  # c0 = 2.1
    "train_c2_exp2": ("Training data - simulation", 2, 8, 11, 12, 2), # c0 = 3.4
    "train_c2_exp3": ("Training data - simulation", 2, 8, 13, 14, 2), # c0 = 0.7
    "test_c1":       ("Test data - simulation", 1, 0, 1, 2, 1),       # tau = 50 s
    "test_c2":       ("Test data - simulation", 1, 4, 5, 6, 2),       # c0 = 1.5
}


def read_run(xlsx, name, _cache={}):
    sheet, hrow, tc, cic, coc, comp = WORKBOOK_RUNS[name]
    key = (sheet, hrow)
    if key not in _cache:
        _cache[key] = pd.read_excel(xlsx, sheet_name=sheet, header=hrow)
    df = _cache[key]
    t = pd.to_numeric(df.iloc[:, tc], errors="coerce").to_numpy()
    cin = pd.to_numeric(df.iloc[:, cic], errors="coerce").to_numpy()
    cout = pd.to_numeric(df.iloc[:, coc], errors="coerce").to_numpy()
    m = ~np.isnan(t) & ~np.isnan(cin)
    return t[m], cin[m], np.nan_to_num(cout[m]), comp


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig2(xlsx, out, show_inlet):
    """Paper Fig. 2(a,b): single-solute training elution curves."""
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL[0] + 0.5, PANEL[1]))
    sets = [(axes[0], ["train_c1_exp1", "train_c1_exp2", "train_c1_exp3"], 1, "-", 3.0, "(a)"),
            (axes[1], ["train_c2_exp1", "train_c2_exp2", "train_c2_exp3"], 2, DASHDOT, 3.5, "(b)")]
    for ax, runs, comp, ls, ymax, tag in sets:
        for name in runs:
            t, cin, cout, _ = read_run(xlsx, name)
            if show_inlet:
                ax.plot(t, cin, color="0.6", lw=0.6)
            ax.plot(t, cout, color=RED, linestyle=ls)
        format_axes(ax, comp, ymax)
        panel_tag(ax, tag)
    fig.subplots_adjust(wspace=0.35)
    path = os.path.join(out, "fig2_workbook.png")
    fig.savefig(path); plt.close(fig)
    print("saved", path)


def fig3a4a(xlsx, out, show_inlet):
    """Paper Fig. 3(a) and 4(a): test-run elution curves (workbook = ED model)."""
    fig, axes = plt.subplots(1, 2, figsize=(2 * PANEL[0] + 0.5, PANEL[1]))
    for ax, name, comp, ymax, tag in [(axes[0], "test_c1", 1, 3.0, "(a) component 1, tau = 50 s"),
                                      (axes[1], "test_c2", 2, 3.0, "(b) component 2, c$^0$ = 1.5 mg/mL")]:
        t, cin, cout, _ = read_run(xlsx, name)
        if show_inlet:
            ax.plot(t, cin, color="0.6", lw=0.6, label="inlet")
        ax.plot(t, cout, color=RED, label="ED model (workbook)")
        format_axes(ax, comp, ymax)
        ax.legend(loc="upper right")
        panel_tag(ax, tag)
    fig.subplots_adjust(wspace=0.35)
    path = os.path.join(out, "fig3a4a_workbook.png")
    fig.savefig(path); plt.close(fig)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="data/workbook/training data for PINN.xlsx", help="training data for PINN.xlsx")
    ap.add_argument("--out", default="3_exact_reference_dg/figures", help="output folder")
    ap.add_argument("--inlet", action="store_true", help="also plot the inlet pulses")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    paper_style()
    fig2(a.xlsx, a.out, a.inlet)
    fig3a4a(a.xlsx, a.out, a.inlet)


if __name__ == "__main__":
    main()
