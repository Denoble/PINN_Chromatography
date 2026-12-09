"""
table_main_real.py
==================
Table 2 of the main results: the real-data study in one table (both enantiomers), built from
5_real_data_study/results/summary.csv and the comparison with the exploration
(results/comparison_with_exploration.csv).

Columns: held-out outlet error (OE3, OE7), learned isotherm vs the independently measured isotherm,
isotherm spread (0 = a single curve), plate number implied by the dispersion, and whether the
exploration's independent runs (2_real_data_exploration) verify the held-out error.

Usage: python 5_real_data_study/table_main_real.py   -> 5_real_data_study/figures/table_main_real.md
"""
import argparse
import csv
import os
from collections import defaultdict

import numpy as np

ROWS = [("ED-fitted", "Classical: ED model with the measured isotherm, D fitted (no network)"),
        ("B1", "B1: same network, no physics"),
        ("M1", "M1: free q* (PANACHE), published D"),
        ("M1D", "M1: free q*, D fitted"),
        ("LANGD", "Langmuir PINN, D fitted"),
        ("MONO", "Monotone-isotherm PINN, published D"),
        ("MONOD", "Monotone-isotherm PINN, D fitted"),
        ("M3", "M3: q* = c·f(c), published D"),
        ("M3D", "**M3: q* = c·f(c), D fitted**")]


def ms(v, f="{:.3f}", sd=True):
    v = np.array([x for x in v if x not in ("", None) and np.isfinite(float(x))], float)
    if v.size == 0:
        return "–"
    if v.size == 1 or not sd:
        return f.format(v.mean())
    return (f + " ± " + f).format(v.mean(), v.std(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="5_real_data_study/results")
    ap.add_argument("--out", default="5_real_data_study/figures/table_main_real.md")
    a = ap.parse_args()
    S = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(a.results, "summary.csv"))):
        S[(int(r["enantiomer"]), r["model"])].append(r)
    V = {}
    cmp_file = os.path.join(a.results, "comparison_with_exploration.csv")
    if os.path.exists(cmp_file):
        for r in csv.DictReader(open(cmp_file)):
            V[(int(r["enantiomer"]), r["model"])] = r["verdict"]

    def verified(tag):
        out = []
        for e, run in ((1, "OE3"), (2, "OE7")):
            v = V.get((e, tag), "")
            if v == "agree":
                out.append(f"{run}: ✔ same")
            elif v.startswith("differ"):
                out.append(f"{run}: differs ({'ours lower' if 'this study' in v else 'theirs lower'})")
        return "; ".join(out) if out else "–"

    L = ["**Table 2. PINNs on real measured chromatograms** (Tröger's base enantiomers on Chiralpak AD, "
         "Mihlbachler et al. 2002). Each model learns from three measured runs and predicts the paper's held-out "
         "run; mean ± SD over 5 seeds (classical baseline: one deterministic fit). Isotherm: learned q*(c) "
         "against the independently measured isotherm points (relative L2). Spread (median over seeds): departure of the predicted "
         "q* from a single curve of c (0 = a true isotherm). N = uL/(2D), median over seeds. Last column: whether the independent "
         "exploration runs (`2_real_data_exploration/`, 1–2 seeds, different code) give the same held-out error. "
         "Paper (PANACHE): 0.03 (OE3), 0.08 (OE7).\n",
         "| Model | Held-out OE3 | Held-out OE7 | Isotherm vs measured (enant. 1 / 2) | Spread (1 / 2) | "
         "Plates N (1 / 2) | Independent exploration |",
         "|---|---|---|---|---|---|---|"]
    for tag, name in ROWS:
        e1, e2 = S.get((1, tag), []), S.get((2, tag), [])
        if not e1 and not e2:
            continue
        col = lambda g, k, f="{:.3f}": ms([x[k] for x in g], f)
        iso = f"{col(e1, 'iso')} / {col(e2, 'iso')}" if tag != "ED-fitted" else "(uses it)"
        med = lambda g, k, f: (f.format(float(np.median([float(x[k]) for x in g]))) if g else "–")
        spread = f"{med(e1, 'spread', '{:.2f}')} / {med(e2, 'spread', '{:.2f}')}"
        N = f"{med(e1, 'N', '{:,.0f}')} / {med(e2, 'N', '{:,.0f}')}"
        L.append(f"| {name} | {col(e1, 'test')} | {col(e2, 'test')} | {iso} | {spread} | {N} | {verified(tag)} |")
    md = "\n".join(L) + "\n"
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
