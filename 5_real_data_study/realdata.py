"""
realdata.py
===========
Data loading, scaling and evaluation for the REAL (experimental) case study:
pure enantiomers of Troeger's base on Chiralpak AD (Mihlbachler et al. 2002), as used in
Subraveti et al. (2023), section 4. NumPy only (no PyTorch), so it can be tested anywhere.

Data (data/real/, built by 5_real_data_study/build_real_data.py):
  enantiomer 1 (less retained): OE1-OE4, inlet pulses of 5.52 g/L for 0.5/1/1.5/2 min, 0-12.5 min
  enantiomer 2 (more retained): OE5-OE8, inlet pulses of 1.31/2.62/3.92/5.23 g/L for 2 min, 0-21 min
  train on three runs, test on the paper's held-out run (OE3, OE7)
  isotherms_measured_digitised.csv: independently measured isotherm points of both enantiomers

Scaled variables (as in the paper and in 4_simulation_study/panache_pinn.py):
  z_bar = z/L, t_bar = t/T, c_bar = c/c0, q_bar = q*/c0 (c0 = injected concentration of the run),
  zeta = the injection parameter that varies between runs (tau/2 min for enantiomer 1,
  c0/5.233 g/L for enantiomer 2), so one network covers all runs.
  Residual of the ED model:  c_t + nu1 c_z - nu2 c_zz + nu3 q*_t = 0,
  nu1 = u T/L,  nu2 = D T/L^2,  nu3 = F = (1 - eps)/eps.
"""
import io
import json
import os

import numpy as np

ENANT = {
    1: dict(file="enantiomer1_OE1-OE4_digitised.csv", names=["OE1", "OE2", "OE3", "OE4"],
            train=["OE1", "OE2", "OE4"], test="OE3", zeta_of=lambda c0, tau: tau / 2.0),
    2: dict(file="enantiomer2_OE5-OE8_measured.csv", names=["OE5", "OE6", "OE7", "OE8"],
            train=["OE5", "OE6", "OE8"], test="OE7", zeta_of=lambda c0, tau: c0 / 5.233),
}
C_REF = 6.0      # g/L, scale of the physical concentration fed to isotherm networks (max c ~ 5.5 g/L)


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def rel_l2(pred, ref):
    return float(np.linalg.norm(pred - ref) / max(np.linalg.norm(ref), 1e-300))


def load_csv(path):
    lines = [ln for ln in open(path) if not ln.startswith("#")]
    keys = lines[0].strip().split(",")
    arr = np.loadtxt(io.StringIO("".join(lines[1:])), delimiter=",", ndmin=2)
    return {k: arr[:, i] for i, k in enumerate(keys)}


def load_real(data_dir, enant):
    """Runs of one enantiomer (train runs first, then the test run) and the column data."""
    meta = json.load(open(os.path.join(data_dir, "real_data.json")))
    col = meta["column"]
    E = ENANT[enant]
    d = load_csv(os.path.join(data_dir, E["file"]))
    t = d["t_min"]
    P = dict(L=col["L_cm"], u=col["u_cm_per_min"], eps=col["total_porosity"],
             D=col["D_app_published_cm2_per_min"], T=float(t[-1]))
    runs = []
    for name in E["train"] + [E["test"]]:
        cin, cout = d[f"cin_{name}"], d[f"cout_{name}"]
        c0 = float(cin.max())
        tau = trapz(cin, t) / c0
        runs.append(dict(name=name, t=t, c_in=cin, c_out=cout, c0=c0, tau=tau,
                         zeta=E["zeta_of"](c0, tau), split="test" if name == E["test"] else "train"))
    iso = load_csv(os.path.join(data_dir, "isotherms_measured_digitised.csv"))
    m = iso["enantiomer"] == enant
    return runs, P, dict(c=iso["c_gL"][m], q=iso["q_gL"][m])


def coefficients(P, D=None):
    D = P["D"] if D is None else D
    return dict(nu1=P["u"] * P["T"] / P["L"], nu2=D * P["T"] / P["L"] ** 2, nu3=(1.0 - P["eps"]) / P["eps"])


def points(z_bar, t_bar, r):
    """Network input rows (z/L, t/T, zeta, c0 in g/L) for run r."""
    z, t = np.broadcast_arrays(np.asarray(z_bar, float), np.asarray(t_bar, float))
    return np.column_stack([z.ravel(), t.ravel(), np.full(z.size, r["zeta"]), np.full(z.size, r["c0"])])


def henry_from_retention(runs, P):
    """Initial guess of the Henry constant from the TRAINING runs only:
    peak time ~ (L/u)(1 + F H) + tau/2  ->  H = ((t_peak - tau/2) u/L - 1)/F."""
    F = (1.0 - P["eps"]) / P["eps"]
    tr = [r["t"][np.argmax(r["c_out"])] - 0.5 * r["tau"] for r in runs if r["split"] == "train"]
    return max(0.1, (np.mean(tr) * P["u"] / P["L"] - 1.0) / F)


def build_training_arrays(runs, P, n_colloc, n_ic, seed):
    """Stack the training points of all training runs (equal sizes per run)."""
    from scipy.stats import qmc
    tr = [r for r in runs if r["split"] == "train"]
    inlet_X, inlet_y, outlet_X, outlet_y, ic_X, col_X = [], [], [], [], [], []
    for k, r in enumerate(tr):
        tb = r["t"] / P["T"]
        inlet_X.append(points(0.0, tb, r)); inlet_y.append(r["c_in"] / r["c0"])
        outlet_X.append(points(1.0, tb, r)); outlet_y.append(r["c_out"] / r["c0"])
        ic_X.append(points(np.linspace(0.0, 1.0, n_ic), 0.0, r))
        lhs = qmc.LatinHypercube(d=2, seed=seed + k).random(n_colloc)
        col_X.append(points(lhs[:, 0], lhs[:, 1], r))
    return dict(inlet_X=np.stack(inlet_X), inlet_y=np.stack(inlet_y), outlet_X=np.stack(outlet_X),
                outlet_y=np.stack(outlet_y), ic_X=np.stack(ic_X), col_X=np.stack(col_X))


# ---------------------------------------------------------------------------- evaluation
def isotherm_cloud(predict, runs, P, nz=101, t_stride=2):
    """(c, q*) pairs in g/L predicted over the whole column for all runs (points with c > 2% of c0)."""
    cs, qs = [], []
    zb = np.linspace(0.0, 1.0, nz)
    for r in runs:
        tb = r["t"][::t_stride] / P["T"]
        Z, T = np.meshgrid(zb, tb)
        cb, qb = predict(points(Z, T, r))
        c, q = cb * r["c0"], qb * r["c0"]
        m = c > 0.02 * r["c0"]
        cs.append(c[m]); qs.append(q[m])
    return np.concatenate(cs), np.concatenate(qs)


def isotherm_metrics(c, q, meas, n_bins=30):
    """Compare a predicted (c, q*) cloud with the measured isotherm points.

    q_pred(c_i) = median of the predicted q* within +/-2% of max(c) around each measured c_i
    (for a model whose q* is a function of c this is just that function).
    spread = mean over c-bins of (q90 - q10 of the residuals about a straight-line fit of q* on c
             inside the bin) / median q*: 0 for a single-valued isotherm, large when one c has
             many q* values (the free-q* loophole).
    """
    out = dict(n_cloud=int(c.size))
    if c.size < 50:
        return dict(out, relL2_isotherm_vs_measured=float("nan"), within_10pct=float("nan"),
                    within_5pct=float("nan"), isotherm_spread=float("nan"), n_compared=0)
    w = 0.02 * c.max()
    qp, qm = [], []
    for ci, qi in zip(meas["c"], meas["q"]):
        sel = np.abs(c - ci) <= w
        if sel.sum() >= 5:
            qp.append(np.median(q[sel])); qm.append(qi)
    qp, qm = np.array(qp), np.array(qm)
    edges = np.linspace(0.05 * c.max(), 0.95 * c.max(), n_bins + 1)
    spreads = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (c >= lo) & (c < hi)
        if sel.sum() >= 10:
            slope, icpt = np.polyfit(c[sel], q[sel], 1)
            p10, p90 = np.percentile(q[sel] - (slope * c[sel] + icpt), [10, 90])
            p50 = np.median(q[sel])
            if abs(p50) > 1e-9:
                spreads.append((p90 - p10) / abs(p50))
    return dict(out,
                relL2_isotherm_vs_measured=rel_l2(qp, qm) if qp.size else float("nan"),
                within_10pct=float(np.mean(np.abs(qp - qm) <= 0.10 * np.abs(qm))) if qp.size else float("nan"),
                within_5pct=float(np.mean(np.abs(qp - qm) <= 0.05 * np.abs(qm))) if qp.size else float("nan"),
                isotherm_spread=float(np.mean(spreads)) if spreads else float("nan"),
                n_compared=int(qp.size))


def evaluate(predict, runs, P, meas_iso):
    """predict: X -> (c_bar, q_bar) as numpy arrays. Returns metrics and small arrays for figures."""
    out, curves = {}, {}
    for r in runs:
        tb = r["t"] / P["T"]
        c_out = predict(points(1.0, tb, r))[0] * r["c0"]
        c_in = predict(points(0.0, tb, r))[0] * r["c0"]
        meas = r["c_out"]
        ip, im = int(np.argmax(c_out)), int(np.argmax(meas))
        out[r["name"]] = dict(
            split=r["split"], c0=r["c0"], tau=r["tau"],
            relL2_outlet_vs_measured=rel_l2(c_out, meas),
            relL2_inlet=rel_l2(c_in, r["c_in"]),
            peak_pred=float(c_out[ip]), peak_measured=float(meas[im]),
            peak_time_pred=float(r["t"][ip]), peak_time_measured=float(r["t"][im]),
            mass_out_over_in_pred=trapz(c_out, r["t"]) / trapz(r["c_in"], r["t"]),
            mass_out_over_in_measured=trapz(meas, r["t"]) / trapz(r["c_in"], r["t"]))
        curves[f"{r['name']}_t"] = r["t"]
        curves[f"{r['name']}_c_out_pred"] = c_out
        curves[f"{r['name']}_c_out_meas"] = meas
    c, q = isotherm_cloud(predict, runs, P)
    iso = isotherm_metrics(c, q, meas_iso)
    rng = np.random.default_rng(0)
    keep = rng.choice(c.size, size=min(c.size, 4000), replace=False) if c.size else np.array([], int)
    curves["iso_cloud_c"], curves["iso_cloud_q"] = c[keep], q[keep]
    curves["iso_meas_c"], curves["iso_meas_q"] = meas_iso["c"], meas_iso["q"]
    return out, iso, curves


def plates(P, D):
    """Plate number N = u L/(2 D) and plate height H = L/N implied by a dispersion coefficient."""
    N = P["u"] * P["L"] / (2.0 * D)
    return dict(D_app=D, plates_N=N, plate_height_cm=P["L"] / N)
