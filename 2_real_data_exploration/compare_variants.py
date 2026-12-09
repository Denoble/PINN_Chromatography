"""Compare every trained model with the MEASURED outlet curves (Tröger's base, digitised). Writes
results/variants_vs_measured.csv, results/interior_check.csv and figures 08-12.
Run after train_variants.py and train_panache_torch.py (oe7 seeds 1234, 2025)."""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import make_figures as mf

V = mf.RES / "variants"
trap = mf.trap
LABEL = {"free": "PANACHE (free q*)", "data": "Data-only network", "langmuir": "Langmuir PINN",
         "mono": "Monotone-isotherm PINN"}
COL = {"free": mf.BLUE, "data": "#8a8a8a", "langmuir": mf.ORANGE, "mono": mf.AQUA}


def runs():
    """(case, model, fitD, seed, npz) for every finished run, including the original-script PANACHE runs."""
    out = []
    for s in (1234, 2025):
        f = mf.RES / f"oe7_seed{s}.npz"
        if f.exists():
            out.append(("oe7", "free", False, s, np.load(f)))
    for f in sorted(V.glob("*.npz")):
        parts = f.stem.split("_")
        case, model, fitd, seed = parts[0], parts[1], "fitD" in parts, int(parts[-1][4:])
        out.append((case, model, fitd, seed, np.load(f)))
    return out


def shape(t, c):
    i = int(c.argmax()); dt = t[1] - t[0]
    h = 0.1 * c[i]
    left = np.where(c[:i] < h)[0]; right = np.where(c[i:] < h)[0]
    As = np.nan
    if len(left) and len(right):
        As = (t[i + right[0]] - t[i]) / (t[i] - t[left[-1]])
    d = np.diff(c) / dt
    return dict(t_peak=t[i], peak=c[i], As10=As, max_rise=d.max(), max_fall=-d.min(), min_value=c.min())


def name(model, fitd):
    return LABEL[model] + (" + fitted D" if fitd else "")


def main():
    R = runs()
    rows = [("case", "model", "D_ax", "seed", "run", "role", "rel_L2", "peak_measured", "peak_model", "t_peak_measured",
             "t_peak_model", "As10_measured", "As10_model", "max_fall_measured", "max_fall_model", "max_rise_measured",
             "max_rise_model", "min_model", "mass_model_over_measured", "fitted_params")]
    for case, model, fitd, seed, r in R:
        test = str(r["test_name"]) if "test_name" in r.files else "OE7"
        names = [k[:-7] for k in r.files if k.endswith("_pred_c")]
        params = json.loads(str(r["params"])) if "params" in r.files else {"D_ax_cm2_min": 0.1071}
        for nm in names:
            t, d, p = r[nm + "_t"], r[nm + "_data"], r[nm + "_pred_c"]
            sd, sp = shape(t, d), shape(t, p)
            rows.append((case, model, "fitted" if fitd else "fixed", seed, nm, "held out" if nm == test else "training",
                         f"{mf.l2(p, d):.3f}", f"{sd['peak']:.2f}", f"{sp['peak']:.2f}", f"{sd['t_peak']:.2f}",
                         f"{sp['t_peak']:.2f}", f"{sd['As10']:.2f}", f"{sp['As10']:.2f}", f"{sd['max_fall']:.2f}",
                         f"{sp['max_fall']:.2f}", f"{sd['max_rise']:.2f}", f"{sp['max_rise']:.2f}",
                         f"{sp['min_value']:.3f}", f"{trap(p, t) / trap(d, t):.3f}",
                         json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in params.items()})))
    with open(mf.RES / "variants_vs_measured.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    held = [x for x in rows[1:] if x[5] == "held out"]
    for x in held:
        print(x[:8], x[-1])

    # ---- figure 08/09: held-out measured curve against each model (first seed of each) ----
    for case, fig_name, xlim in [("oe7", "08_models_vs_measured_OE7.png", (11, 21.5)),
                                 ("oe3", "09_models_vs_measured_OE3.png", (6.5, 12.5))]:
        sel = [(m, fd, s, r) for c, m, fd, s, r in R if c == case and s == 1234]
        if not sel:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(13.3, 4.6), gridspec_kw=dict(width_ratios=[1.4, 1]))
        test = str(sel[0][3]["test_name"]) if "test_name" in sel[0][3].files else "OE7"
        t, d = sel[0][3][test + "_t"], sel[0][3][test + "_data"]
        ax[0].plot(t, d, color=mf.INK, lw=3, label=f"{test} measured (held out)")
        for m, fd, s, r in sel:
            p = r[test + "_pred_c"]
            ax[0].plot(t, p, color=COL[m], ls="--" if fd else "-", lw=1.8,
                       label=f"{name(m, fd)}: L2 {mf.l2(p, d):.3f}")
            ax[1].plot(t, p - d, color=COL[m], ls="--" if fd else "-", lw=1.5)
        ax[0].set_xlim(*xlim); ax[1].set_xlim(*xlim)
        ax[0].set_xlabel("time (min)"); ax[0].set_ylabel("outlet concentration (g/L)"); ax[0].legend(fontsize=9)
        ax[1].axhline(0, color=mf.INK, lw=0.8); ax[1].set_xlabel("time (min)"); ax[1].set_ylabel("model minus measured (g/L)")
        ax[0].set_title(f"Held-out measured run {test} (Tröger's base, digitised)", fontsize=12)
        ax[1].set_title("Error against the measurement", fontsize=12)
        mf.save(fig, fig_name)

    # ---- interior check (open problem 1): is q* a single-valued function of c inside the column? ----
    irows = [("case", "model", "D_ax", "seed", "q_spread_at_same_c", "negative_c_fraction", "min_c_g_per_L")]
    fig, ax = plt.subplots(1, 3, figsize=(13.3, 4.2), sharey=True)
    shown = {"free": 0, "mono": 1, "langmuir": 2}
    for case, model, fitd, seed, r in R:
        if case != "oe7" or model == "data":
            continue
        C, Q = r["C"].ravel(), r["Q"].ravel()
        bins = np.linspace(0.05 * C.max(), C.max(), 30)
        idx = np.digitize(C, bins)
        spread = [np.percentile(Q[idx == k], 95) - np.percentile(Q[idx == k], 5) for k in range(1, len(bins)) if (idx == k).sum() > 20]
        irows.append((case, model, "fitted" if fitd else "fixed", seed, f"{np.mean(spread) / max(Q.max(), 1e-9):.3f}",
                      f"{(C < -0.01 * C.max()).mean():.4f}", f"{C.min():.3f}"))
        if model in shown and seed == 1234 and (model == "free" or not fitd):
            a = ax[shown[model]]
            a.plot(C[::7], Q[::7], ".", ms=1.5, color=COL[model], alpha=0.5)
            a.set_title(f"{name(model, fitd)}\nspread of q* at equal c: {irows[-1][4]}", fontsize=11)
            a.set_xlabel("c inside the column (g/L), predicted")
    ax[0].set_ylabel("q* inside the column (g/L), predicted")
    mf.save(fig, "10_interior_q_vs_c.png")
    with open(mf.RES / "interior_check.csv", "w", newline="") as f:
        csv.writer(f).writerows(irows)
    for x in irows: print(x)

    # ---- figure 11: learned isotherms (predicted) ----
    fig, ax = plt.subplots(1, 2, figsize=(13.3, 4.4))
    for j, case in enumerate(["oe7", "oe3"]):
        for c, m, fd, s, r in R:
            if c != case or m not in ("langmuir", "mono"):
                continue
            pr = json.loads(str(r["params"]))
            ax[j].plot(r["cgrid"], r["qgrid"], color=COL[m], ls="--" if fd else "-", lw=1.6,
                       label=f"{name(m, fd)}, seed {s}, N≈{pr['N_apparent']:.0f}")
        if case == "oe7":
            x = np.linspace(0, 5.5, 200)
            ax[j].plot(x, 28.25 * x * (0.1212 + 2 * 0.0139 * x) / (1 + 0.1212 * x + 0.0139 * x ** 2), color=mf.INK, lw=1,
                       label="three-layer model of the original study (a model, not data)")
        ax[j].set_title(f"{'Enantiomer 2 (OE5-OE8)' if case == 'oe7' else 'Enantiomer 1 (OE1-OE4)'}: isotherms the PINNs learned",
                        fontsize=11)
        ax[j].set_xlabel("c (g/L)"); ax[j].set_ylabel("q* (g/L), predicted"); ax[j].legend(fontsize=8)
    mf.save(fig, "11_learned_isotherms.png")

    # ---- figure 12: held-out relative L2 per model and seed ----
    fig, ax = plt.subplots(1, 2, figsize=(13.3, 4.2))
    for j, case in enumerate(["oe7", "oe3"]):
        labels = []
        for k, (m, fd) in enumerate([("data", False), ("free", False), ("langmuir", False), ("langmuir", True),
                                     ("mono", False), ("mono", True)]):
            vals = [float(x[6]) for x in held if x[0] == case and x[1] == m and (x[2] == "fitted") == fd]
            labels.append(name(m, fd))
            for v in vals:
                ax[j].plot(v, k, "o", color=COL[m], ms=9, mfc="white" if fd else COL[m])
        ax[j].set_yticks(range(len(labels))); ax[j].set_yticklabels(labels, fontsize=10)
        ax[j].set_xscale("log"); ax[j].set_xlabel("relative L₂ on the held-out measured run (log)")
        ax[j].set_title("OE7 (enantiomer 2)" if case == "oe7" else "OE3 (enantiomer 1)", fontsize=12)
        ax[j].invert_yaxis()
    mf.save(fig, "12_heldout_error_by_model.png")


if __name__ == "__main__":
    main()
