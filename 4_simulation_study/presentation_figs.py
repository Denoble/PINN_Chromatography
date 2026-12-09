"""
presentation_figs.py
====================
Builds the presentation figures and the main results table from the saved runs.

Inputs (from the repository root, defaults shown)
  --results 4_simulation_study/results   folders written by 4_simulation_study/panache_pinn.py and 4_simulation_study/b2_gp.py
                             (metrics.json + predictions.npz)
  --data    data/dg          DG reference files (.npz) from 3_exact_reference_dg/dg_one_solute.py
  --seed    1                seed shown in the field / isotherm figures
  --out     4_simulation_study/figures

Outputs
  figP1_reference.png   workbook outlet vs converged DG (test runs): the training
                        data are numerically smoothed
  figP2_seeds.png       field error vs DG for every seed and model, both components
                        (shows M1's seed-dependence and M3's fix)
  figP3_field_c2.png    component 2: DG vs M1 vs M3 space-time field, errors, and
                        the outlet curves (all match at the outlet)
  figP4_isotherm.png    inferred isotherm, M1 vs M3, both components
  table_main.md         compact results table (mean +/- SD over seeds)

Usage
  python 4_simulation_study/presentation_figs.py
  python 4_simulation_study/presentation_figs.py --seed 0
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Fixed categorical order (colour follows the model, never its rank)
COLORS = {"B1": "#f2a600", "M1": "#257de0", "M2": "#ee7fac", "M3": "#00b894"}
REF_COLOR = "#222222"      # DG
WB_COLOR = "#f47230"       # workbook
MODELS = ["B1", "M1", "M2", "M3"]
TEST = {1: "test_c1", 2: "test_c2"}
TRAIN = {1: ["train_c1_exp1", "train_c1_exp2", "train_c1_exp3"],
         2: ["train_c2_exp1", "train_c2_exp2", "train_c2_exp3"]}
PAPER_FIELD = 0.04          # paper's reported field error (vs its own reference)


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
        "xtick.color": "#555555", "ytick.color": "#555555",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "legend.frameon": False, "lines.linewidth": 2.0,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def no_grid(ax):
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_metrics(results):
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "*", "metrics.json"))):
        folder = os.path.basename(os.path.dirname(path))
        if "quick" in folder:
            continue
        m = json.load(open(path))
        cfg = m.get("config", {})
        tag = cfg.get("tag") or folder.split("_")[0]
        comp = int(cfg.get("comp", 0))
        test = m["runs"].get(TEST.get(comp, ""), {})
        rows.append(dict(folder=os.path.dirname(path), model=tag, comp=comp,
                         data=cfg.get("train_data", "workbook"), seed=int(cfg.get("seed", 0)),
                         field=test.get("relL2_field_vs_dg"), iso=test.get("relL2_isotherm"),
                         iso5=test.get("isotherm_within_5pct"),
                         out_wb=test.get("relL2_outlet_vs_workbook"),
                         out_dg=test.get("relL2_outlet_vs_dg")))
    return rows


def find(rows, model, comp, data="workbook", seed=None):
    hits = [r for r in rows if r["model"] == model and r["comp"] == comp and r["data"] == data
            and (seed is None or r["seed"] == seed)]
    return hits


def load_dg(data, name):
    return np.load(os.path.join(data, name + ".npz"))


def load_pred(folder, name):
    path = os.path.join(folder, "predictions.npz")
    if not os.path.exists(path):
        return None
    p = np.load(path)
    return {k: p[f"{name}_{k}"] for k in ("C", "Q", "c_out") if f"{name}_{k}" in p.files}


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def fig_reference(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, comp, title in [(axes[0], 1, "Component 1 (Langmuir), test run"),
                            (axes[1], 2, "Component 2 (anti-Langmuir), test run")]:
        d = load_dg(data, TEST[comp])
        err = np.linalg.norm(d["c_out_workbook"] - d["c_out"]) / np.linalg.norm(d["c_out"])
        ax.plot(d["t"], d["c_out"], color=REF_COLOR, lw=1.6, label="DG, converged (this work)")
        ax.plot(d["t"], d["c_out_workbook"], "--", color=WB_COLOR, lw=2.0,
                label="Workbook (paper's training data)")
        i = np.flatnonzero(d["c_out"] > 0.01 * d["c_out"].max())
        ax.set_xlim(max(d["t"][i[0]] - 40, 0), min(d["t"][i[-1]] + 40, d["t"][-1]))
        ax.set_title(f"{title}\nrel. L2 difference {err:.3f}")
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("outlet concentration (mg/mL)")
    axes[0].legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    path = os.path.join(out, "figP1_reference.png"); fig.savefig(path); plt.close(fig)
    print("saved", path)


def fig_seeds(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    rng = np.random.default_rng(0)
    for ax, comp in zip(axes, (1, 2)):
        labels = []
        x = 0
        for model in MODELS:
            for data, filled in (("workbook", True), ("dg", False)):
                hits = [r for r in find(rows, model, comp, data) if r["field"] is not None]
                if not hits:
                    continue
                v = np.array([r["field"] for r in hits])
                jitter = rng.uniform(-0.12, 0.12, v.size)
                c = COLORS[model]
                ax.scatter(x + jitter, v, s=46, color=c if filled else "white",
                           edgecolor=c, linewidth=1.8, zorder=3)
                ax.plot([x - 0.25, x + 0.25], [np.median(v)] * 2, color="#333333", lw=1.4, zorder=4)
                labels.append(f"{model}\n{'workbook' if data == 'workbook' else 'DG data'}\n(n={v.size})")
                x += 1
        ax.axhline(PAPER_FIELD, color="#999999", lw=1, ls=":", zorder=1)
        ax.text(-0.45, PAPER_FIELD * 0.92, "paper: 0.04 (vs its own reference)",
                ha="left", va="top", fontsize=7.5, color="#666666")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_yscale("log")
        ax.set_title(f"Component {comp}: field error vs DG, test run")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("relative L2 error of c(z,t)\n(one dot per seed, bar = median)")
    fig.tight_layout()
    path = os.path.join(out, "figP2_seeds.png"); fig.savefig(path); plt.close(fig)
    print("saved", path)


def fig_field(rows, data, seed, out, comp=2):
    name = TEST[comp]
    d = load_dg(data, name)
    c0 = float(d["c_in"].max())
    zb, tb = d["z"] / float(d["L"]), d["t"] / float(d["t"][-1])
    preds, errs = {}, {}
    for model in ("M1", "M3"):
        hit = find(rows, model, comp, "workbook", seed)
        if not hit or load_pred(hit[0]["folder"], name) is None:
            print(f"  skip field figure: no predictions for {model} comp{comp} seed{seed}")
            return
        preds[model] = load_pred(hit[0]["folder"], name)
        errs[model] = hit[0]["field"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), layout="constrained")
    panels = [(axes[0, 0], d["C"] / c0, "DG reference (converged)"),
              (axes[0, 1], preds["M1"]["C"] / c0, f"M1, paper's formulation (error {errs['M1']:.3f})"),
              (axes[0, 2], preds["M3"]["C"] / c0, f"M3, q* = c f(c) (error {errs['M3']:.3f})")]
    for ax, F, title in panels:
        im = ax.pcolormesh(zb, tb, np.clip(F, 0, 1.05), cmap="Blues", vmin=0, vmax=1,
                           shading="auto", rasterized=True)
        ax.set_title(title); ax.set_xlabel("z / L"); ax.set_ylabel("t / t0"); no_grid(ax)
    fig.colorbar(im, ax=axes[0, :].tolist(), label="c / c0", shrink=0.9)

    emax = max(np.abs(preds[m]["C"] - d["C"]).max() / c0 for m in ("M1", "M3"))
    for ax, model in ((axes[1, 1], "M1"), (axes[1, 2], "M3")):
        E = np.abs(preds[model]["C"] - d["C"]) / c0
        im2 = ax.pcolormesh(zb, tb, E, cmap="Oranges", vmin=0, vmax=emax,
                            shading="auto", rasterized=True)
        ax.set_title(f"|{model} - DG| / c0"); ax.set_xlabel("z / L"); ax.set_ylabel("t / t0"); no_grid(ax)
    fig.colorbar(im2, ax=axes[1, 1:].tolist(), label="|error| / c0", shrink=0.9)

    ax = axes[1, 0]
    ax.plot(d["t"], d["c_out"], color=REF_COLOR, lw=1.6, label="DG")
    ax.plot(d["t"], d["c_out_workbook"], color=WB_COLOR, lw=3, alpha=0.45, label="Workbook")
    ax.plot(d["t"], preds["M1"]["c_out"], "--", color=COLORS["M1"], lw=1.8, label="M1")
    ax.plot(d["t"], preds["M3"]["c_out"], ":", color=COLORS["M3"], lw=2.2, label="M3")
    i = np.flatnonzero(d["c_out"] > 0.01 * d["c_out"].max())
    ax.set_xlim(max(d["t"][i[0]] - 40, 0), min(d["t"][i[-1]] + 40, d["t"][-1]))
    ax.set_title("Outlet (z = L): both PINNs fit it")
    ax.set_xlabel("time (s)"); ax.set_ylabel("c (mg/mL)"); ax.legend(fontsize=8)
    fig.suptitle(f"Component {comp}, test run (c0 = {c0:.1f} mg/mL), seed {seed}")
    path = os.path.join(out, "figP3_field_c2.png"); fig.savefig(path); plt.close(fig)
    print("saved", path)


def fig_isotherm(rows, data, seed, out):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.4))
    marks = ["o", "s", "^", "D"]
    for i, comp in enumerate((1, 2)):
        names = TRAIN[comp] + [TEST[comp]]
        iso = load_dg(data, names[0])
        H, b, p = float(iso["H"]), float(iso["b"]), float(iso["p"])
        for j, model in enumerate(("M1", "M3")):
            ax = axes[i, j]
            hit = find(rows, model, comp, "workbook", seed)
            cmax = 0.0
            if hit:
                for k, name in enumerate(names):
                    pr = load_pred(hit[0]["folder"], name)
                    if pr is None:
                        continue
                    c, q = pr["C"][:, -1], pr["Q"][:, -1]
                    c0 = float(load_dg(data, name)["c_in"].max())
                    m = c > 0.02 * c0
                    ax.plot(c[m][::4], q[m][::4], marks[k], ms=4.5, mfc="none",
                            color=COLORS[model], mew=1.1, alpha=0.85,
                            label="network q* (outlet, all runs)" if k == 0 else None)
                    cmax = max(cmax, c[m].max() if m.any() else 0)
            cc = np.linspace(0, max(cmax, 1e-3), 200)
            qq = H * cc / (1 + p * b * cc)
            ax.fill_between(cc, 0.95 * qq, 1.05 * qq, color="#bbbbbb", alpha=0.5, lw=0, label="true +/- 5%")
            ax.plot(cc, qq, color=REF_COLOR, lw=1.6, label="true isotherm")
            e = hit[0]["iso"] if hit else float("nan")
            kind = "Langmuir" if p > 0 else "anti-Langmuir"
            ax.set_title(f"{model}, component {comp} ({kind}): error {e:.3f}")
            ax.set_xlabel("c (mg/mL)"); ax.set_ylabel("q* (mg/mL)")
            if i == 0 and j == 0:
                ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path = os.path.join(out, "figP4_isotherm.png"); fig.savefig(path); plt.close(fig)
    print("saved", path)


def table(rows, out):
    def ms(v, d=3):
        v = np.array([x for x in v if x is not None and np.isfinite(x)])
        if v.size == 0:
            return "-"
        return f"{v.mean():.{d}f}" if v.size == 1 else f"{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}"

    lines = ["| Comp. | Model | Training data | Seeds | Field vs DG | Isotherm error | Isotherm within 5% | Outlet vs DG | Outlet vs workbook |",
             "|---|---|---|---|---|---|---|---|---|"]
    for comp in (1, 2):
        for model in ["B2"] + MODELS:
            for data in ("workbook", "dg"):
                h = find(rows, model, comp, data)
                if not h:
                    continue
                lines.append(f"| {comp} | {model} | {'workbook' if data == 'workbook' else 'DG'} | {len(h)} | "
                             f"{ms([r['field'] for r in h])} | {ms([r['iso'] for r in h])} | "
                             f"{ms([r['iso5'] for r in h], 2)} | {ms([r['out_dg'] for r in h])} | "
                             f"{ms([r['out_wb'] for r in h])} |")
    md = "\n".join(lines)
    path = os.path.join(out, "table_main.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="4_simulation_study/results")
    ap.add_argument("--data", default="data/dg")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="4_simulation_study/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    style()
    rows = load_metrics(a.results)
    print(f"{len(rows)} runs found in {a.results}")
    fig_reference(a.data, a.out)
    fig_seeds(rows, a.out)
    fig_field(rows, a.data, a.seed, a.out)
    fig_isotherm(rows, a.data, a.seed, a.out)
    table(rows, a.out)


if __name__ == "__main__":
    main()
