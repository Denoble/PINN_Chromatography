"""
ed_baseline.py
==============
Classical baseline on the REAL data: "measure the isotherm, then simulate".

The equilibrium-dispersive (ED) model is solved with the independently MEASURED isotherm of
each enantiomer (Mihlbachler et al. 2002, digitised from Subraveti et al. 2023, Fig. 10),
fitted by q = a1 c + a2 c^2 + a3 c^3 through the origin and continued linearly beyond the
largest measured concentration. Two dispersion settings:
  published : D = 0.1071 cm^2/min (value in the authors' released code)
  fitted    : D chosen to minimise the outlet error on the three TRAINING runs (test run unseen)

Solver: finite volumes (500 cells), upwind convection, central dispersion, explicit time steps,
written for the conserved quantity n = c + F q*(c); a plain inlet c(0, t) = c_in(t) and a
zero-gradient outlet. On a linear isotherm it reproduces the analytical retention time and
conserves mass to 0.1 %.

Usage:  python 5_real_data_study/ed_baseline.py            (writes 5_real_data_study/results/ED_e1/ and ED_e2/; ~5 min)
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realdata import load_real, rel_l2, trapz, plates  # noqa: E402


def measured_isotherm_fit(meas):
    c, q = np.r_[0.0, meas["c"]], np.r_[0.0, meas["q"]]
    a = np.linalg.lstsq(np.column_stack([c, c ** 2, c ** 3]), q, rcond=None)[0]
    cmax = c.max()
    f = lambda x: a[0] * x + a[1] * x ** 2 + a[2] * x ** 3
    slope = a[0] + 2 * a[1] * cmax + 3 * a[2] * cmax ** 2
    return (lambda x: np.where(x <= cmax, f(x), f(cmax) + slope * (x - cmax))), a


def solve_ed(t, c_in, qfun, P, D, n_cells=500):
    L, u = P["L"], P["u"]
    F = (1.0 - P["eps"]) / P["eps"]
    dz = L / n_cells
    cg = np.linspace(0.0, 15.0, 6001)
    ng = cg + F * qfun(cg)
    if np.any(np.diff(ng) <= 0):
        raise ValueError("isotherm table is not monotone")
    inv = lambda n: np.interp(n, ng, cg)
    n = np.zeros(n_cells)
    dt = 0.4 * min(dz / u, dz * dz / (2.0 * D))
    out, now = np.zeros_like(t), 0.0
    for k, T in enumerate(t):
        while now < T - 1e-12:
            h = min(dt, T - now)
            c = inv(n)
            cl = np.interp(now + 0.5 * h, t, c_in)
            cp = np.r_[cl, c, c[-1]]
            flux = u * cp[:-1] - D * (cp[1:] - cp[:-1]) / dz
            flux[0] = u * cl
            n = n - h * (flux[1:] - flux[:-1]) / dz
            now += h
        out[k] = inv(n)[-1]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--out", default="5_real_data_study/results")
    ap.add_argument("--enant", type=int, nargs="+", default=[1, 2])
    a = ap.parse_args()
    for e in a.enant:
        runs, P, meas = load_real(a.data, e)
        qfun, coef = measured_isotherm_fit(meas)
        train = [r for r in runs if r["split"] == "train"]

        def train_err(logD):
            return np.mean([rel_l2(solve_ed(r["t"], r["c_in"], qfun, P, np.exp(logD)), r["c_out"]) for r in train])

        fit = minimize_scalar(train_err, bounds=(np.log(0.003), np.log(0.3)), method="bounded",
                              options=dict(xatol=0.02))
        for label, D in (("published", P["D"]), ("fitted", float(np.exp(fit.x)))):
            tag = f"ED-{label}"
            outdir = os.path.join(a.out, f"{tag}_e{e}")
            os.makedirs(outdir, exist_ok=True)
            res, curves = {}, {}
            for r in runs:
                sim = solve_ed(r["t"], r["c_in"], qfun, P, D)
                res[r["name"]] = dict(split=r["split"], relL2_outlet_vs_measured=rel_l2(sim, r["c_out"]),
                                      peak_pred=float(sim.max()), peak_measured=float(r["c_out"].max()),
                                      peak_time_pred=float(r["t"][np.argmax(sim)]),
                                      peak_time_measured=float(r["t"][np.argmax(r["c_out"])]),
                                      mass_out_over_in_pred=trapz(sim, r["t"]) / trapz(r["c_in"], r["t"]))
                curves[f"{r['name']}_t"], curves[f"{r['name']}_c_out_pred"] = r["t"], sim
                curves[f"{r['name']}_c_out_meas"] = r["c_out"]
            cc = np.linspace(0, meas["c"].max(), 200)
            curves["iso_cloud_c"], curves["iso_cloud_q"] = cc, qfun(cc)
            curves["iso_meas_c"], curves["iso_meas_q"] = meas["c"], meas["q"]
            summary = dict(config=dict(model=tag, enant=e, seed=0, isotherm="measured (cubic fit)",
                                       isotherm_coefficients=list(map(float, coef)), dispersion=label),
                           dispersion=plates(P, D), runs=res,
                           isotherm=dict(relL2_isotherm_vs_measured=float("nan"), isotherm_spread=0.0,
                                         note="uses the measured isotherm itself"))
            json.dump(summary, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
            np.savez_compressed(os.path.join(outdir, "curves.npz"), **curves)
            test = next(r for r in runs if r["split"] == "test")
            print(f"enantiomer {e}, {tag:13s} D = {D:.4f} cm2/min: test {test['name']} outlet rel L2 "
                  f"{res[test['name']]['relL2_outlet_vs_measured']:.3f}, training mean "
                  f"{np.mean([res[r['name']]['relL2_outlet_vs_measured'] for r in train]):.3f}")


if __name__ == "__main__":
    main()
