"""
summarize.py
============
Collect every 4_simulation_study/results/*/metrics.json (PINN models from panache_pinn.py and the
Gaussian process from b2_gp.py) into one table: one row per
(model, component, training data), mean +/- standard deviation over seeds,
for the TEST run of each component.

Usage (from the repository root)
-----
  python 4_simulation_study/summarize.py                     # prints the table, writes 4_simulation_study/results/summary.md and .csv
  python 4_simulation_study/summarize.py --results 4_simulation_study/results --all-runs   # also list every individual run

Columns
-------
  outlet/wb   relative L2 error of the test outlet curve vs the paper's workbook data
  outlet/DG   ... vs the converged DG solution
  field/DG    relative L2 error of the whole space-time field vs DG   (PINNs only)
  iso err     relative L2 error of the inferred isotherm q*(c)         (PINNs only)
  iso 5%      fraction of field points with q* within +/-5% of the truth
  |res|       mean |PDE residual| on fresh collocation points          (PINNs only)
  time        training time in minutes
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

PAPER = {1: 0.04, 2: 0.04}          # Subraveti et al. 2023, single-solute test runs
ORDER = ["B2", "B1", "M1", "M1long", "M1fp64", "M2", "M2mean", "M3", "M3A", "M3Amean"]


def load(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*", "metrics.json"))):
        folder = os.path.basename(os.path.dirname(path))
        if "-quick" in folder:
            continue
        with open(path) as f:
            m = json.load(f)
        cfg = m.get("config", {})
        tag = cfg.get("tag") or ("B2" if folder.startswith("B2_") else folder.split("_")[0])
        test = next((v for v in m["runs"].values() if v.get("split") == "test"), None)
        if test is None:
            continue
        rows.append(dict(
            folder=folder, model=tag, comp=int(cfg.get("comp", 0)),
            train_data=cfg.get("train_data", "workbook"), seed=int(cfg.get("seed", 0)),
            outlet_wb=test.get("relL2_outlet_vs_workbook"),
            outlet_dg=test.get("relL2_outlet_vs_dg"),
            field_dg=test.get("relL2_field_vs_dg"),
            iso_err=test.get("relL2_isotherm"),
            iso_5=test.get("isotherm_within_5pct"),
            residual=m.get("mean_abs_pde_residual_fresh"),
            time_min=(m.get("train_time_s", m.get("fit_time_s", np.nan)) or np.nan) / 60.0,
            mass=test.get("mass_out_over_in"),
        ))
    return rows


def stat(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return np.nan, np.nan, 0
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0, int(v.size)


def fmt(mean, sd, n, digits=3):
    if not np.isfinite(mean):
        return "-"
    return f"{mean:.{digits}f}" if n <= 1 else f"{mean:.{digits}f} ± {sd:.{digits}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="4_simulation_study/results")
    ap.add_argument("--all-runs", action="store_true", help="also list every individual run")
    a = ap.parse_args()

    rows = load(a.results)
    if not rows:
        raise SystemExit(f"no metrics.json found under {a.results}/")

    groups = {}
    for r in rows:
        groups.setdefault((r["comp"], r["model"], r["train_data"]), []).append(r)

    def sort_key(k):
        comp, model, data = k
        return (comp, ORDER.index(model) if model in ORDER else len(ORDER), model, data)

    cols = ["outlet_wb", "outlet_dg", "field_dg", "iso_err", "iso_5", "residual", "time_min"]
    head = ["comp", "model", "train data", "seeds", "outlet/wb", "outlet/DG", "field/DG",
            "iso err", "iso 5%", "|res|", "time (min)"]
    table = []
    for key in sorted(groups, key=sort_key):
        comp, model, data = key
        g = groups[key]
        cells = [str(comp), model, data, str(len(g))]
        for c in cols:
            mean, sd, n = stat([r[c] for r in g])
            digits = 1 if c == "time_min" else (2 if c == "iso_5" else (4 if c == "residual" else 3))
            cells.append(fmt(mean, sd, n, digits))
        table.append(cells)

    # markdown table, with the paper's value as a reference row per component
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    last_comp = None
    for cells in table:
        if cells[0] != last_comp:
            last_comp = cells[0]
            ref = ["**" + cells[0] + "**", "**paper**", "workbook", "-",
                   f"**{PAPER[int(cells[0])]:.3f}**\\*", "-", "-", "-", "-", "-", "-"]
            lines.append("| " + " | ".join(ref) + " |")
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    note = ("\n\n\\* The paper's 0.04 is a space-time field error against its own (unpublished) "
            "200-cell reference; the closest published-data comparison is our outlet/wb column.")
    print(md + note)

    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# Results summary (test runs, mean ± SD over seeds)\n\n" + md + note + "\n")
    with open(os.path.join(a.results, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comp", "model", "train_data", "seeds"] + [f"{c}_{s}" for c in cols for s in ("mean", "sd")])
        for key in sorted(groups, key=sort_key):
            comp, model, data = key
            g = groups[key]
            out = [comp, model, data, len(g)]
            for c in cols:
                mean, sd, _ = stat([r[c] for r in g])
                out += [mean, sd]
            w.writerow(out)

    if a.all_runs:
        print("\nAll runs:")
        for r in sorted(rows, key=lambda r: (r["comp"], r["model"], r["train_data"], r["seed"])):
            print(f"  {r['folder']:40s} outlet/wb {r['outlet_wb']:.4f}  outlet/DG {r['outlet_dg']:.4f}  "
                  f"field/DG {r['field_dg'] if r['field_dg'] is not None else float('nan'):.4f}  "
                  f"time {r['time_min']:.1f} min")
    print(f"\nwritten {os.path.join(a.results, 'summary.md')} and summary.csv  ({len(rows)} runs)")


if __name__ == "__main__":
    main()
