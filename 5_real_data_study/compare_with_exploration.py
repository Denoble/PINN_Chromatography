"""
compare_with_exploration.py
===========================
Side-by-side comparison of the two independent real-data studies on the SAME measured data:

  exploration : 2_real_data_exploration/ (Rajesh Shukla): PyTorch port of ChromPANACHE, SciPy L-BFGS-B
                to convergence, random bias initialisation, seed 1234 (and 2025 for some OE7 runs)
  this study  : 5_real_data_study/ (Gitansh Dandona): 300 Adam + up to 6000 L-BFGS steps, zero biases,
                five seeds per model (0-4)

For every model both studies ran, it lists the held-out outlet error, the fitted dispersion D and plate
number N, and classifies the pair:
  "agree"    : every exploration value lies within the range of the five seeds of this study
               (or within 0.02 of it) -> reported once, verified by both
  "differ"   : otherwise; the lower held-out error is the better result on the same data
Optionally (--workbook) the enantiomer-1 predictions of this study are also scored against the
authors' own enantiomer-1 curves in the paper's workbook, the reference the exploration used.

Outputs: 5_real_data_study/results/comparison_with_exploration.md and .csv,
         5_real_data_study/figures/figR4_comparison.png
Usage:   python 5_real_data_study/compare_with_exploration.py [--workbook "data/workbook/training data for PINN.xlsx"]
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

# exploration model names -> tags of this study
MAP = {("free", "fixed"): "M1", ("free", "fitted"): "M1D", ("data", "fixed"): "B1",
       ("langmuir", "fitted"): "LANGD", ("langmuir", "fixed"): "LANG",
       ("mono", "fitted"): "MONOD", ("mono", "fixed"): "MONO"}
NAMES = {"B1": "No physics (data only)", "M1": "Free q* (PANACHE), published D", "M1D": "Free q*, D fitted",
         "LANG": "Langmuir, published D", "LANGD": "Langmuir, D fitted", "MONO": "Monotone, published D",
         "MONOD": "Monotone, D fitted", "M3": "M3, published D", "M3D": "M3, D fitted"}
ORDER = ["M1", "B1", "LANGD", "LANG", "MONOD", "MONO", "M1D", "M3", "M3D"]
CASE = {"oe3": 1, "oe7": 2}


def exploration(path):
    out = defaultdict(list)          # (enant, tag) -> list of dict(seed, err, D, N, H, b)
    for r in csv.DictReader(open(path)):
        if r["role"] != "held out":
            continue
        tag = MAP.get((r["model"], r["D_ax"]))
        p = json.loads(r["fitted_params"])
        D = p["D_ax_cm2_min"]
        out[(CASE[r["case"]], tag)].append(dict(seed=int(r["seed"]), err=float(r["rel_L2"]), D=D,
                                                N=1.964875841 * 10.0 / (2 * D), H=p.get("H"), b=p.get("b_L_per_g")))
    return out


def this_study(results, workbook_e1=None):
    out = defaultdict(list)
    for f in glob.glob(os.path.join(results, "*", "metrics.json")):
        if "-quick" in f or os.path.basename(os.path.dirname(f)).startswith("ED-"):
            continue
        m = json.load(open(f))
        c = m["config"]
        test = [k for k, r in m["runs"].items() if r["split"] == "test"][0]
        row = dict(seed=c["seed"], err=m["runs"][test]["relL2_outlet_vs_measured"], D=m["dispersion"]["D_app"],
                   N=m["dispersion"]["plates_N"], H=m.get("learned", {}).get("H"), b=m.get("learned", {}).get("b"))
        if workbook_e1 is not None and c["enant"] == 1:
            cv = np.load(os.path.join(os.path.dirname(f), "curves.npz"))
            t_wb, c_wb = workbook_e1[test]
            pred = np.interp(t_wb, cv[f"{test}_t"], cv[f"{test}_c_out_pred"])
            row["err_vs_workbook"] = float(np.linalg.norm(pred - c_wb) / np.linalg.norm(c_wb))
        out[(c["enant"], c["tag"])].append(row)
    return out


def read_workbook_e1(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)

    def cols(sheet, idx, start):
        rows = list(wb[sheet].iter_rows(values_only=True))[start:]
        a = [[r[j] for j in idx] for r in rows if all(isinstance(r[j], (int, float)) for j in idx)]
        return np.array(a, float).T

    t, _, co = cols("Test data - experiment", [0, 1, 2], 2)
    return {"OE3": (t, co)}


def fmt(v, f="{:.3f}"):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exploration", default="2_real_data_exploration/results/variants_vs_measured.csv")
    ap.add_argument("--results", default="5_real_data_study/results")
    ap.add_argument("--figures", default="5_real_data_study/figures")
    ap.add_argument("--workbook", default=None)
    ap.add_argument("--tol", type=float, default=0.02)
    a = ap.parse_args()
    E = exploration(a.exploration)
    wb = read_workbook_e1(a.workbook) if a.workbook and os.path.exists(a.workbook) else None
    S = this_study(a.results, wb)

    rows, lines = [], []
    lines.append("# Real data: exploration (2_real_data_exploration) vs this study (5_real_data_study)\n")
    lines.append("Same measured data, same held-out runs (OE3, OE7). Exploration: one or two seeds (1234, 2025); "
                 "this study: five seeds, mean ± SD [min–max]. 'Agree' = every exploration value inside this "
                 f"study's seed range widened by {a.tol}; otherwise the lower held-out error is the better result.\n")
    for enant in (1, 2):
        test = "OE3" if enant == 1 else "OE7"
        lines.append(f"\n## Enantiomer {enant} (held-out {test}; paper {0.03 if enant == 1 else 0.08})\n")
        hdr = "| Model | Exploration error | This study error | Verdict | Exploration D (N) | This study D (N) |"
        if wb is not None and enant == 1:
            hdr += " This study vs workbook OE3 |"
        lines.append(hdr)
        lines.append("|" + "---|" * (hdr.count("|") - 1))
        for tag in ORDER:
            e, s = E.get((enant, tag), []), S.get((enant, tag), [])
            if not e and not s:
                continue
            se = np.array([x["err"] for x in s]) if s else np.array([])
            ee = [x["err"] for x in e]
            if e and s.__len__():
                lo, hi = se.min() - a.tol, se.max() + a.tol
                verdict = "agree" if all(lo <= v <= hi for v in ee) else (
                    "differ: this study better" if se.mean() < np.mean(ee) else "differ: exploration better")
            else:
                verdict = "only this study" if s else "only exploration"
            e_txt = ", ".join(f"{v:.3f}" for v in ee) if e else "-"
            s_txt = f"{se.mean():.3f} ± {se.std(ddof=1):.3f} [{se.min():.3f}–{se.max():.3f}]" if se.size > 1 else (
                f"{se[0]:.3f}" if se.size else "-")
            eD = ", ".join(f"{x['D']:.4f} ({x['N']:.0f})" for x in e) if e else "-"
            sD = (f"{np.mean([x['D'] for x in s]):.4f} ({np.mean([x['N'] for x in s]):.0f})") if s else "-"
            line = f"| {NAMES.get(tag, tag)} | {e_txt} | {s_txt} | {verdict} | {eD} | {sD} |"
            if wb is not None and enant == 1:
                wv = [x.get("err_vs_workbook") for x in s if x.get("err_vs_workbook") is not None]
                line += f" {np.mean(wv):.3f} ± {np.std(wv, ddof=1):.3f} |" if len(wv) > 1 else " - |"
            lines.append(line)
            rows.append(dict(enantiomer=enant, model=tag, exploration_errors=e_txt,
                             this_study_mean=float(se.mean()) if se.size else None,
                             this_study_sd=float(se.std(ddof=1)) if se.size > 1 else None,
                             this_study_min=float(se.min()) if se.size else None,
                             this_study_max=float(se.max()) if se.size else None, verdict=verdict,
                             exploration_D=eD, this_study_D=sD))
    md = "\n".join(lines) + "\n"
    os.makedirs(a.results, exist_ok=True)
    open(os.path.join(a.results, "comparison_with_exploration.md"), "w").write(md)
    with open(os.path.join(a.results, "comparison_with_exploration.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(md)

    # figure: every seed of this study (dots) vs the exploration's runs (stars), log scale
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.figures, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    for ax, enant in zip(axes, (1, 2)):
        tags = [t for t in ORDER if (enant, t) in S or (enant, t) in E]
        for i, t in enumerate(tags):
            s = [x["err"] for x in S.get((enant, t), [])]
            e = [x["err"] for x in E.get((enant, t), [])]
            if s:
                ax.plot(np.full(len(s), i) + np.linspace(-0.12, 0.12, len(s)), s, "o", color="#1F6F78", ms=5,
                        label="this study (5 seeds)" if i == 0 else None)
            if e:
                ax.plot(np.full(len(e), i) + 0.28, e, "*", color="#A0451F", ms=12,
                        label="exploration (1-2 seeds)" if i == 0 else None)
        ax.axhline(0.03 if enant == 1 else 0.08, color="k", ls=":", lw=1, label="paper (PANACHE)")
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels([NAMES[t] for t in tags], rotation=35, ha="right", fontsize=8)
        ax.set_yscale("log")
        ax.set_title(f"Enantiomer {enant}: held-out {'OE3' if enant == 1 else 'OE7'}, error vs measured", fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("relative L2 error")
    fig.tight_layout()
    fig.savefig(os.path.join(a.figures, "figR4_comparison.png"), dpi=200)
    print("figure:", os.path.join(a.figures, "figR4_comparison.png"))


if __name__ == "__main__":
    main()
