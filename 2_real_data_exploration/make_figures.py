"""Deck figures. usage: python make_figures.py [data] [pinn]   (default: all)"""
import sys, csv
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import train_panache_torch as tp

HERE = Path(__file__).resolve().parent
FIG, RES = HERE / "figures", HERE / "results"
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, VIOLET, INK = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7", "#222222"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "lines.linewidth": 2,
                     "legend.frameon": False, "savefig.dpi": 220})
trap = getattr(np, "trapezoid", None) or np.trapz


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name); plt.close(fig); print("saved", name)


def shape(t, c):
    """Width at 10 % height and asymmetry As = back half-width / front half-width."""
    i = int(c.argmax()); h = 0.1 * c[i]
    l = np.where(c[:i] < h)[0][-1]; r = i + np.where(c[i:] < h)[0][0]
    tl = np.interp(h, c[l:l+2], t[l:l+2]); tr = np.interp(h, c[r-1:r+1][::-1], t[r-1:r+1][::-1])
    return t[i], c[i], tr - tl, (tr - t[i]) / (t[i] - tl)


def fig_data():
    sets = [("SIMULATED: component 1", "sim_c1", "time (s)"),
            ("SIMULATED: component 2", "sim_c2", "time (s)"),
            ("MEASURED: Tröger's base, enantiomer 2", "oe7", "time (min)")]
    fig, ax = plt.subplots(1, 3, figsize=(13.3, 4))
    rows = [("case", "run", "t_peak", "peak", "width_10pct", "asymmetry")]
    for a, (title, case, xl) in zip(ax, sets):
        train, test, *_ = tp.load(case)
        for k, (r, col) in enumerate(zip(train, (BLUE, ORANGE, AQUA))):
            name = r["name"] if case == "oe7" else f"training {k+1}"
            a.plot(r["t"], r["cout"], color=col, label=name)
        name = test["name"] if case == "oe7" else "test"
        a.plot(test["t"], test["cout"], color=INK, ls="--", label=f"{name} (held out)" if case == "oe7" else "held out")
        for r in train + [test]:
            rows.append((case, r["name"], *[f"{v:.3f}" for v in shape(r["t"], r["cout"])]))
        a.set_title(title, fontsize=12); a.set_xlabel(xl); a.legend(fontsize=9)
    ax[0].set_ylabel("outlet concentration (g/L)")
    ax[0].set_xlim(180, 420); ax[1].set_xlim(240, 500); ax[2].set_xlim(9, 21)
    save(fig, "01_elution_data.png")
    with open(RES / "peak_shapes.csv", "w") as f:
        csv.writer(f).writerows(rows)
    for r in rows: print(r)


def l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def fig_pinn():
    cases = [(c, l) for c, l in [("oe7", "Experiment OE7"), ("sim_c1", "Simulation, component 1"), ("sim_c2", "Simulation, component 2")]
             if (RES / f"{c}_seed1234.npz").exists()]
    n = len(cases)
    res = {c: np.load(RES / f"{c}_seed1234.npz") for c, _ in cases}
    key = {c: ("OE7" if c == "oe7" else "test") for c, _ in cases}

    fig, ax = plt.subplots(1, n, figsize=(4.45 * n, 4), squeeze=False)
    for a, (c, title) in zip(ax[0], cases):
        r, k = res[c], key[c]
        t, d, p = r[k + "_t"], r[k + "_data"], r[k + "_pred_c"]
        a.plot(t, d, color=INK, ls="--", label="Measured" if c == "oe7" else "Simulated reference")
        a.plot(t, p, color=BLUE, label="Our PINN")
        a.set_title(f"{title}\nrelative L₂ = {l2(p, d):.3f}", fontsize=12)
        a.set_xlabel("time (min)" if c == "oe7" else "time (s)")
        on = np.where(d > 0.01 * d.max())[0]
        a.set_xlim(t[on[0]] * 0.85, min(t[-1], t[on[-1]] * 1.15)); a.legend(fontsize=9)
    ax[0, 0].set_ylabel("outlet concentration (g/L)")
    save(fig, "03_pinn_heldout_elution.png")

    fig, ax = plt.subplots(1, n, figsize=(4.45 * n, 4), squeeze=False)
    for a, (c, title) in zip(ax[0], cases):
        r = res[c]
        for nm, col in zip([k[:-7] for k in r.files if k.endswith("_pred_c")], (BLUE, ORANGE, VIOLET, AQUA)):
            a.plot(r[nm + "_pred_c"], r[nm + "_pred_q"], ".", ms=3, color=col, label=nm)
        x = np.linspace(0, max(r[k].max() for k in r.files if k.endswith("_data")), 200)
        if c == "oe7":   # paper eq. 10b with c1 = 0 and SI Table S2
            y = 28.25 * x * (0.1212 + 2 * 0.0139 * x) / (1 + 0.1212 * x + 0.0139 * x**2); lab = "three-layer model"
        elif c == "sim_c1":
            y = x / (1 + 0.1 * x); lab = "true isotherm"
        else:
            y = 1.19 * x / (1 - 0.1 * x); lab = "true isotherm (H = 1.19)"
        a.plot(x, y, color=INK, lw=1.5, label=lab)
        a.set_title(title, fontsize=12); a.set_xlabel("c at outlet (g/L)"); a.legend(fontsize=8, markerscale=3)
    ax[0, 0].set_ylabel("inferred q* (g/L)")
    save(fig, "04_pinn_isotherms.png")

    fig, ax = plt.subplots(1, n, figsize=(4.45 * n, 4), squeeze=False, sharey=True)
    for a, (c, title) in zip(ax[0], cases):
        h = res[c]["history"]
        for v, col, lab in zip(h.T, (VIOLET, ORANGE, BLUE, AQUA), ("initial", "inlet", "elution", "mass balance (PDE)")):
            a.semilogy(np.arange(1, len(v) + 1), v, color=col, lw=1.2, label=lab)
        a.set_title(f"{title}\n{len(h):,} L-BFGS iterations", fontsize=12); a.set_xlabel("iteration")
    ax[0, 0].set_ylabel("loss term"); ax[0, -1].legend(fontsize=9)
    save(fig, "05_pinn_loss_history.png")

    fig, ax = plt.subplots(2, n, figsize=(4.45 * n, 6.6), squeeze=False)
    for j, (c, title) in enumerate(cases):
        r = res[c]
        for i, (field, lab) in enumerate([("C", "c(z, t)"), ("Q", "q*(z, t)")]):
            a = ax[i, j]
            im = a.pcolormesh(r["z"], r["t"] / r["t"][-1], r[field], cmap="Blues", shading="auto", rasterized=True)
            a.grid(False); a.set_title(f"{title}: {lab}", fontsize=11); a.set_xlabel("z / L"); a.set_ylabel("t / t₀")
            fig.colorbar(im, ax=a)
    save(fig, "06_pinn_fields.png")

    rows = [("case", "run", "role", "rel_L2_outlet", "peak_data", "peak_pred", "t_peak_data", "t_peak_pred", "mass_out_pred_over_data", "iterations")]
    for c, _ in cases:
        r = res[c]
        for nm in [k[:-7] for k in r.files if k.endswith("_pred_c")]:
            t, d, p = r[nm + "_t"], r[nm + "_data"], r[nm + "_pred_c"]
            role = "test" if nm == key[c] else "train"
            rows.append((c, nm, role, f"{l2(p, d):.4f}", f"{d.max():.3f}", f"{p.max():.3f}", f"{t[d.argmax()]:.2f}",
                         f"{t[p.argmax()]:.2f}", f"{trap(p, t)/trap(d, t):.3f}", int(r["iters"])))
        if c != "oe7":   # field error against our DG solution of the same test case
            dg = next(HERE.parent.rglob(f"data_dg/test_c{c[-1]}.npz"), None)
            if dg:
                g = np.load(dg)
                P = np.array([np.interp(g["z"] / 25.0, r["z"], row) for row in r["C"]])
                print(c, "field rel L2 vs DG:", round(l2(P, g["C"]), 4))
    with open(RES / "pinn_metrics.csv", "w") as f:
        csv.writer(f).writerows(rows)
    for r in rows: print(r)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["data", "pinn"]:
        {"data": fig_data, "pinn": fig_pinn}[w]()
