"""
summarize_real.py
=================
Collects results/real/*/metrics.json (PINN runs from real_pinn.py and the ED baselines from
ed_baseline.py) into one table, mean +/- SD over seeds, per enantiomer and model:

  test outlet error   relative L2 against the measured held-out chromatogram (OE3 or OE7)
  train outlet error  mean over the three training runs
  isotherm vs meas.   relative L2 against the independently measured isotherm points
  within 10 %         share of measured isotherm points matched within 10 %
  spread              departure of the predicted q* from a single curve (0 = a true isotherm)
  D, N                apparent dispersion (cm^2/min) and the plate number N = u L/(2D) it implies

Usage:  python real/summarize_real.py      -> results/real/summary.md and summary.csv
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

ORDER = ["ED-published", "ED-fitted", "B1", "M1", "M1D", "LANGD", "MONOD", "M3", "M3D", "LANG", "MONO"]
LABEL = {
    "ED-published": "ED model, measured isotherm, published D (no network)",
    "ED-fitted": "ED model, measured isotherm, D fitted on training runs (no network)",
    "B1": "B1 data only (no physics)",
    "M1": "M1 free q* (PANACHE), published D",
    "M1D": "M1 free q*, D fitted",
    "LANG": "Langmuir PINN, published D",
    "LANGD": "Langmuir PINN, D fitted",
    "MONO": "Monotone-isotherm PINN, published D",
    "MONOD": "Monotone-isotherm PINN, D fitted",
    "M3": "M3 q* = c f(c), published D",
    "M3D": "M3 q* = c f(c), D fitted",
}
PAPER = {1: 0.03, 2: 0.08}


def ms(v, fmt="{:.3f}"):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return "-"
    if v.size == 1:
        return fmt.format(v[0])
    return (fmt + " ± " + fmt).format(v.mean(), v.std(ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/real")
    ap.add_argument("--include-quick", action="store_true")
    a = ap.parse_args()
    groups = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.results, "*", "metrics.json"))):
        if "-quick" in f and not a.include_quick:
            continue
        m = json.load(open(f))
        c = m["config"]
        tag = c.get("tag") or c.get("model")
        enant = c.get("enant")
        test = [r for r in m["runs"].values() if r["split"] == "test"][0]
        train = [r["relL2_outlet_vs_measured"] for r in m["runs"].values() if r["split"] == "train"]
        iso = m.get("isotherm", {})
        groups[(enant, tag)].append(dict(
            seed=c.get("seed", 0), test=test["relL2_outlet_vs_measured"], train=float(np.mean(train)),
            iso=iso.get("relL2_isotherm_vs_measured"), w10=iso.get("within_10pct"),
            spread=iso.get("isotherm_spread"), D=m["dispersion"]["D_app"], N=m["dispersion"]["plates_N"],
            minutes=m.get("train_time_s", float("nan")) / 60.0, run=os.path.basename(os.path.dirname(f))))

    rows_csv, lines = [], []
    lines.append("# Real-data results (Troeger's base enantiomers, Mihlbachler et al. 2002)\n")
    lines.append("Test = the paper's held-out run (enantiomer 1: OE3; enantiomer 2: OE7), never used in training. "
                 "Mean ± SD over seeds. Published PANACHE test errors: 0.03 (OE3), 0.08 (OE7).\n")
    for enant in (1, 2):
        lines.append(f"\n## Enantiomer {enant} (test {'OE3' if enant == 1 else 'OE7'}; paper {PAPER[enant]})\n")
        lines.append("| Model | seeds | Test outlet error | Train outlet error | Isotherm vs measured | "
                     "Within 10 % | Spread | D (cm²/min) | Plates N | Minutes |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        tags = sorted({t for (e, t) in groups if e == enant},
                      key=lambda t: ORDER.index(t) if t in ORDER else len(ORDER))
        for t in tags:
            g = groups[(enant, t)]
            col = lambda k: [x[k] for x in g]
            lines.append(f"| {LABEL.get(t, t)} | {len(g)} | {ms(col('test'))} | {ms(col('train'))} | "
                         f"{ms(col('iso'))} | {ms(col('w10'), '{:.2f}')} | {ms(col('spread'))} | "
                         f"{ms(col('D'), '{:.4f}')} | {ms(col('N'), '{:.0f}')} | {ms(col('minutes'), '{:.0f}')} |")
            for x in g:
                rows_csv.append(dict(enantiomer=enant, model=t, **x))
    md = "\n".join(lines) + "\n"
    with open(os.path.join(a.results, "summary.md"), "w") as f:
        f.write(md)
    if rows_csv:
        with open(os.path.join(a.results, "summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
            w.writeheader(); w.writerows(rows_csv)
    print(md)


if __name__ == "__main__":
    main()
