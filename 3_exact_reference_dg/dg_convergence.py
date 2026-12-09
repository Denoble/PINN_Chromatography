"""
dg_convergence.py
=================
L1 convergence study (increasing number of elements K) for the DG solver in
dg_one_solute.py.  Put this file in the same folder as dg_one_solute.py.

Two modes
---------
--mode smooth   (default)
    Linear isotherm q* = H c (b = 0) and a smooth inlet pulse
        c_in(t) = c0 sin^2(pi t / tau)   for 0 <= t <= tau, 0 afterwards.
    The equation becomes  R c_t + v c_z = D c_zz  (R = 1 + F H), whose exact
    solution on a semi-infinite column with Dirichlet inflow is
        c(z,t) = int_0^t c_in(t - s) f(z, s) ds,
        f(z,s) = z / sqrt(4 pi D' s^3) * exp(-(z - v' s)^2 / (4 D' s)),
    with v' = v/R, D' = D/R (derivative of the Ogata-Banks step response).
    The column is long enough that the outlet has no influence at the final
    time.  Expected L1 order: N + 1.

--mode paper
    The paper's nonlinear problem (workbook run, real parameters), compared
    with a finer DG reference solution (self-convergence).  The L1 error of
    the concentration profile c(z, t_snap) is computed at a fixed time.
    The solution has thin near-shock fronts (Pe ~ 7200), so the observed
    order approaches N + 1 only once h resolves the front width.

L1 error:  || c_h - c_ref ||_L1 = integral over the column of |c_h - c_ref| dz,
computed with Gauss-Legendre quadrature inside every element.  The table also
shows it relative to || c_ref ||_L1.

Usage (Windows PowerShell, in the project folder)
-----
  python dg_convergence.py --mode smooth
  python dg_convergence.py --mode smooth --N 1 2 3 --Ks 12 24 48 96 192
  python dg_convergence.py --mode paper --xlsx "training data for PINN.xlsx" --run train_c1_exp2
  python dg_convergence.py --mode paper --xlsx "training data for PINN.xlsx" --run train_c2_exp2 --tsnap 250

Output: a table of L1 errors and observed orders, and a log-log plot
(convergence_<mode>.png).
"""

import argparse
import time

import numpy as np
from numpy.polynomial import legendre as npleg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dg_one_solute import (DGSolver, PARAMS, ISOTHERMS,
                           read_workbook_run, linear_inlet)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def march(solver, inlet, T):
    """Advance from t = 0 to t = T with SSP-RK3; return c at the nodes."""
    nsteps = int(np.ceil(T / solver.dt_max))
    dt = T / nsteps
    u = np.zeros_like(solver.x)
    t = 0.0
    for _ in range(nsteps):
        u1 = solver.limit(u + dt * solver.rhs(u, inlet(t)))
        u2 = solver.limit(0.75 * u + 0.25 * (u1 + dt * solver.rhs(u1, inlet(t + dt))))
        u = solver.limit(u / 3.0 + 2.0 / 3.0 * (u2 + dt * solver.rhs(u2, inlet(t + 0.5 * dt))))
        t += dt
    return solver.c_of_u(u), nsteps, dt


def gauss_points(solver, nq):
    """Gauss-Legendre points and weights in every element of the mesh."""
    xg, wg = npleg.leggauss(nq)
    left = np.arange(solver.K) * solver.h
    z = (left[:, None] + 0.5 * (xg[None, :] + 1.0) * solver.h).ravel()
    w = np.tile(wg * 0.5 * solver.h, solver.K)
    return z, w


def eval_dg(solver, c_nodes, z):
    """Evaluate the piecewise-polynomial DG solution at arbitrary points z."""
    k = np.minimum((z / solver.h).astype(int), solver.K - 1)
    r = np.clip(2.0 * (z - k * solver.h) / solver.h - 1.0, -1.0, 1.0)
    I = solver.ref.interp_matrix(r)                       # (npts, N+1)
    return np.einsum("ij,ji->i", I, c_nodes[:, k])


def orders(hs, errs):
    return [np.nan] + [np.log(errs[i - 1] / errs[i]) / np.log(hs[i - 1] / hs[i])
                       for i in range(1, len(errs))]


def print_table(title, Ks, hs, errs, rels, extra):
    print(f"\n{title}")
    print(f"  {'K':>6} {'h [cm]':>10} {'L1 error':>12} {'relative':>11} {'order':>7}   {'steps':>8} {'wall [s]':>9}")
    for K, h, e, r, o, (n, w) in zip(Ks, hs, errs, rels, orders(hs, errs), extra):
        os_ = "   -  " if np.isnan(o) else f"{o:6.2f}"
        print(f"  {K:6d} {h:10.4f} {e:12.3e} {r:11.3e} {os_:>7}   {n:8d} {w:9.1f}")


# ---------------------------------------------------------------------------
# mode 1: smooth problem with exact solution
# ---------------------------------------------------------------------------
def smooth_study(Ns, Ks, plotfile, positivity=False):
    P = dict(PARAMS)
    P.update(L=12.0, D=0.05)               # moderate Peclet number, smooth solution
    iso = dict(H=1.0, b=0.0, p=+1)         # linear isotherm
    c0, tau, T = 1.0, 15.0, 30.0           # smooth pulse, final time
    F = (1.0 - P["eps"]) / P["eps"]
    R = 1.0 + F * iso["H"]
    vp, Dp = P["v"] / R, P["D"] / R

    def inlet(t):
        return c0 * np.sin(np.pi * t / tau) ** 2 if 0.0 <= t <= tau else 0.0

    # exact solution at time T by composite Gauss quadrature of the convolution
    xs, ws = npleg.leggauss(16)
    edges = np.linspace(T - tau, T, 41)            # c_in(T - s) != 0 only here
    s_nodes = np.concatenate([0.5 * (b - a) * xs + 0.5 * (a + b) for a, b in zip(edges[:-1], edges[1:])])
    s_wts = np.concatenate([0.5 * (b - a) * ws for a, b in zip(edges[:-1], edges[1:])])
    g = c0 * np.sin(np.pi * (T - s_nodes) / tau) ** 2

    def exact(z):
        z = np.asarray(z)[:, None]
        s = s_nodes[None, :]
        f = z / np.sqrt(4.0 * np.pi * Dp * s ** 3) * np.exp(-(z - vp * s) ** 2 / (4.0 * Dp * s))
        return f @ (g * s_wts)

    print("Smooth test: linear isotherm, sin^2 inlet pulse, exact solution")
    print(f"  L = {P['L']} cm, v = {P['v']} cm/s, D = {P['D']} cm^2/s (Pe = {P['v']*P['L']/P['D']:.0f}), "
          f"R = {R}, tau = {tau} s, error measured at t = {T} s")

    plt.figure(figsize=(5.5, 4.2))
    for N in Ns:
        hs, errs, rels, extra = [], [], [], []
        for K in Ks:
            s = DGSolver(1, K=K, N=N, params=P, isotherm=iso, positivity=positivity)
            tic = time.time()
            c_nodes, nsteps, _ = march(s, inlet, T)
            z, w = gauss_points(s, N + 4)
            ce = exact(z)
            ch = eval_dg(s, c_nodes, z)
            e = float(np.sum(w * np.abs(ch - ce)))
            hs.append(s.h); errs.append(e); rels.append(e / float(np.sum(w * np.abs(ce))))
            extra.append((nsteps, time.time() - tic))
        print_table(f"N = {N}  (expected order {N + 1})", Ks, hs, errs, rels, extra)
        line, = plt.loglog(hs, errs, "o-", label=f"N = {N}")
        h_ = np.array([hs[0], hs[-1]])
        plt.loglog(h_, errs[-1] * (h_ / hs[-1]) ** (N + 1), ":", color=line.get_color(),
                   label=f"slope {N + 1}")
    finish_plot(plotfile, "Smooth test vs exact solution")


# ---------------------------------------------------------------------------
# mode 2: paper problem, self-convergence
# ---------------------------------------------------------------------------
def paper_study(xlsx, run, Ns, Ks, Kref, tsnap, plotfile, positivity=False):
    t, cin, _, comp = read_workbook_run(xlsx, run)
    inlet = linear_inlet(t, cin)
    print(f"Paper problem, self-convergence: run {run} (component {comp}), "
          f"profile c(z) at t = {tsnap} s, reference K = {Kref}")
    plt.figure(figsize=(5.5, 4.2))
    for N in Ns:
        sref = DGSolver(comp, K=Kref, N=N, positivity=positivity)
        tic = time.time()
        cref, nref, _ = march(sref, inlet, tsnap)
        print(f"\n  reference K = {Kref}, N = {N}: {nref} steps, {time.time() - tic:.1f} s")
        z, w = gauss_points(sref, N + 3)          # quadrature on the finest mesh
        cr = eval_dg(sref, cref, z)
        norm = float(np.sum(w * np.abs(cr)))
        hs, errs, rels, extra = [], [], [], []
        for K in Ks:
            s = DGSolver(comp, K=K, N=N, positivity=positivity)
            tic = time.time()
            c_nodes, nsteps, _ = march(s, inlet, tsnap)
            e = float(np.sum(w * np.abs(eval_dg(s, c_nodes, z) - cr)))
            hs.append(s.h); errs.append(e); rels.append(e / norm)
            extra.append((nsteps, time.time() - tic))
        print_table(f"N = {N}  (smooth-solution order would be {N + 1})", Ks, hs, errs, rels, extra)
        line, = plt.loglog(hs, errs, "o-", label=f"N = {N}")
        h_ = np.array([hs[0], hs[-1]])
        plt.loglog(h_, errs[-1] * (h_ / hs[-1]) ** (N + 1), ":", color=line.get_color(),
                   label=f"slope {N + 1}")
    finish_plot(plotfile, f"Paper problem ({run}), t = {tsnap} s")


def finish_plot(plotfile, title):
    plt.xlabel("element size h (cm)")
    plt.ylabel("L1 error")
    plt.title(title, fontsize=9)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(plotfile, dpi=200)
    plt.close()
    print(f"\nsaved {plotfile}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["smooth", "paper"], default="smooth")
    ap.add_argument("--N", type=int, nargs="+", default=None, help="polynomial degree(s)")
    ap.add_argument("--Ks", type=int, nargs="+", default=None, help="numbers of elements")
    ap.add_argument("--xlsx", default="data/workbook/training data for PINN.xlsx", help="workbook (paper mode)")
    ap.add_argument("--run", default="train_c1_exp2", help="workbook run (paper mode)")
    ap.add_argument("--Kref", type=int, default=1000, help="reference K (paper mode)")
    ap.add_argument("--tsnap", type=float, default=150.0, help="time of the profile [s] (paper mode)")
    ap.add_argument("--positivity", action="store_true",
                    help="switch on the positivity limiter (it limits the convergence order)")
    a = ap.parse_args()

    if a.mode == "smooth":
        Ns = a.N or [1, 2, 3]
        Ks = a.Ks or [12, 24, 48, 96, 192]
        smooth_study(Ns, Ks, "3_exact_reference_dg/figures/convergence_smooth.png", a.positivity)
    else:
        if not a.xlsx:
            ap.error("--mode paper needs --xlsx")
        Ns = a.N or [3]
        Ks = a.Ks or [125, 250, 500]
        if any(a.Kref % K for K in Ks) or max(Ks) >= a.Kref:
            ap.error("every K must divide Kref and be smaller than it (nested meshes)")
        paper_study(a.xlsx, a.run, Ns, Ks, a.Kref, a.tsnap, f"3_exact_reference_dg/figures/convergence_paper_{a.run}.png", a.positivity)


if __name__ == "__main__":
    main()
