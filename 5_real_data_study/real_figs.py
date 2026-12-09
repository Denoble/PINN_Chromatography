"""
real_figs.py
============
Figures for the real-data study, from 5_real_data_study/results/*/curves.npz and metrics.json
(so they can be remade from the committed results, without retraining):

  5_real_data_study/figures/figR1_test_runs.png    held-out chromatograms OE3 and OE7: measured vs models
  5_real_data_study/figures/figR2_errors.png       test outlet error per model, every seed, both enantiomers
  5_real_data_study/figures/figR3_isotherms.png    q* predicted in the column vs the MEASURED isotherm
  5_real_data_study/figures/table_real.md          copy of 5_real_data_study/results/summary.md

For R1 and R3 the seed with the median test error of each model is shown.
Usage:  python 5_real_data_study/real_figs.py
"""
import argparse
import glob
import json
import os
import shutil
from collections import defaultdict

import numpy as np

COLORS = {"ED-fitted": "#8A857B", "B1": "#A0451F", "M1": "#1F6FD1", "M1D": "#6FA3E6", "LANGD": "#B8860B",
          "MONOD": "#1F6F78", "MONO": "#7FB8BE", "M3": "#4DB39A", "M3D": "#007D66"}
NAMES = {"ED-fitted": "ED + measured isotherm", "B1": "B1 no physics", "M1": "M1 free q*", "M1D": "M1 free q*, D fit",
         "LANGD": "Langmuir, D fit", "MONOD": "Monotone, D fit", "MONO": "Monotone", "M3": "M3", "M3D": "M3, D fit"}
SHOW = ["ED-fitted", "B1", "M1", "M1D", "LANGD", "MONO", "MONOD", "M3", "M3D"]


def load(results):
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(results, "*", "metrics.json")):
        if "-quick" in f:
            continue
        m = json.load(open(f))
        c = m["config"]
        tag = c.get("tag") or c.get("model")
        test = [k for k, r in m["runs"].items() if r["split"] == "test"][0]
        runs[(c["enant"], tag)].append(dict(dir=os.path.dirname(f), m=m, test=test,
                                            err=m["runs"][test]["relL2_outlet_vs_measured"]))
    return runs


def median_run(lst):
    lst = sorted(lst, key=lambda x: x["err"])
    return lst[(len(lst) - 1) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="5_real_data_study/results")
    ap.add_argument("--out", default="5_real_data_study/figures")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out, exist_ok=True)
    R = load(a.results)
    if not R:
        raise SystemExit(f"no results in {a.results}")

    # R1: held-out chromatograms
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, e in zip(axes, (1, 2)):
        meas_done = False
        for tag in SHOW:
            if (e, tag) not in R:
                continue
            r = median_run(R[(e, tag)])
            cv = np.load(os.path.join(r["dir"], "curves.npz"))
            n = r["test"]
            if not meas_done:
                ax.plot(cv[f"{n}_t"], cv[f"{n}_c_out_meas"], "k", lw=2.5, label="measured")
                meas_done = True
            ax.plot(cv[f"{n}_t"], cv[f"{n}_c_out_pred"], "--", lw=1.6, color=COLORS.get(tag),
                    label=f"{NAMES.get(tag, tag)} ({r['err']:.3f})")
        ax.set_xlim((7.5, 12.5) if e == 1 else (12.5, 21))
        ax.set_title(f"Enantiomer {e}: held-out run {'OE3' if e == 1 else 'OE7'}", fontsize=10)
        ax.set_xlabel("time (min)"); ax.set_ylabel("outlet concentration (g/L)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "figR1_test_runs.png"), dpi=200); plt.close(fig)

    # R2: test error per model, every seed
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for ax, e in zip(axes, (1, 2)):
        tags = [t for t in SHOW if (e, t) in R]
        for i, t in enumerate(tags):
            errs = np.array([x["err"] for x in R[(e, t)]])
            ax.bar(i, errs.mean(), color=COLORS.get(t), alpha=0.35, width=0.7)
            ax.plot(np.full(errs.size, i) + np.linspace(-0.15, 0.15, errs.size), errs, "o", color=COLORS.get(t), ms=5)
        ax.axhline(0.03 if e == 1 else 0.08, color="k", ls=":", lw=1, label="paper (PANACHE)")
        ax.set_xticks(range(len(tags))); ax.set_xticklabels([NAMES.get(t, t) for t in tags], rotation=35, ha="right", fontsize=8)
        ax.set_yscale("log"); ax.set_title(f"Enantiomer {e}: test outlet error (each dot one seed)", fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("relative L2 error vs measured")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "figR2_errors.png"), dpi=200); plt.close(fig)

    # R3: isotherms vs measured
    iso_tags = [t for t in ["M1", "M1D", "LANGD", "MONOD", "M3D"] if any((e, t) in R for e in (1, 2))]
    fig, axes = plt.subplots(2, len(iso_tags), figsize=(3.2 * len(iso_tags), 6.2), squeeze=False)
    for row, e in enumerate((1, 2)):
        for col, t in enumerate(iso_tags):
            ax = axes[row, col]
            if (e, t) not in R:
                ax.axis("off"); continue
            r = median_run(R[(e, t)])
            cv = np.load(os.path.join(r["dir"], "curves.npz"))
            iso = r["m"]["isotherm"]
            ax.plot(cv["iso_cloud_c"], cv["iso_cloud_q"], ".", ms=1.2, alpha=0.35, color=COLORS.get(t))
            ax.plot(cv["iso_meas_c"], cv["iso_meas_q"], "s", ms=4, color="#A0451F", label="measured")
            ax.set_title(f"{NAMES.get(t, t)}, enant. {e}\nvs measured {iso['relL2_isotherm_vs_measured']:.3f}, "
                         f"spread {iso['isotherm_spread']:.3f}", fontsize=8)
            ax.set_xlabel("c (g/L)", fontsize=8)
            if col == 0:
                ax.set_ylabel("q* (g/L)", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "figR3_isotherms.png"), dpi=200); plt.close(fig)

    s = os.path.join(a.results, "summary.md")
    if os.path.exists(s):
        shutil.copy(s, os.path.join(a.out, "table_real.md"))
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
