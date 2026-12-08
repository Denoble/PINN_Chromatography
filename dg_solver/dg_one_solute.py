"""
dg_one_solute.py
================
Nodal discontinuous Galerkin (DG) solver for ONE solute in a chromatography
column, using the equilibrium-dispersive (ED) model of Subraveti et al.,
Ind. Eng. Chem. Res. 62 (2023) 5929-5944 (simulated case study).

Model
-----
    dc/dt + F dq*/dt + v dc/dz = D d2c/dz2,          F = (1 - eps)/eps
    q* = H c / (1 + p b c)      p = +1 Langmuir (component 1)
                                p = -1 anti-Langmuir (component 2)
Solved in conservative form with the total concentration u = c + F q*(c):
    du/dt + v dc(u)/dz = D d2c(u)/dz2
Initial condition   c(z, 0) = 0
Inlet  (z = 0)      c(0, t) = c_in(t)   (workbook inlet signal, or a pulse)
Outlet (z = L)      dc/dz   = 0

Discretization
--------------
* K elements of degree N, Gauss-Lobatto-Legendre (GLL) nodes, nodal basis
* convection: upwind flux (flow is left -> right and dc/du > 0)
* diffusion : LDG with alternating fluxes, penalty at the Dirichlet inlet
* time      : SSP-RK3; optional Zhang-Shu positivity limiter on u (off by
              default: at the reference resolution undershoots are ~1e-20, and
              the limiter only adds error and mass loss)
Reference resolution (verified): K = 1000, N = 3.

Usage
-----
  # one workbook run (inlet taken from the workbook):
  python dg_one_solute.py --xlsx "training data for PINN.xlsx" --run train_c1_exp1
  # all eight single-solute workbook runs:
  python dg_one_solute.py --xlsx "training data for PINN.xlsx" --run all
  # an idealised rectangular pulse (no workbook needed):
  python dg_one_solute.py --comp 1 --c0 2.5 --tau 50 --name pulse_c1
  # quick resolution check (also runs K/2 and reports the difference):
  python dg_one_solute.py --xlsx "training data for PINN.xlsx" --run train_c1_exp2 --check

Workbook runs (sheet order):
  train_c1_exp1  component 1, c0 = 2.5,   tau = 96.5 s
  train_c1_exp2  component 1, c0 = 2.5,   tau = 21.2 s
  train_c1_exp3  component 1, c0 = 2.5,   tau = 44.3 s
  train_c2_exp1  component 2, c0 = 2.087, tau = 100 s
  train_c2_exp2  component 2, c0 = 3.387, tau = 100 s
  train_c2_exp3  component 2, c0 = 0.715, tau = 100 s
  test_c1        component 1, c0 = 2.5,   tau = 50 s
  test_c2        component 2, c0 = 1.5,   tau = 100 s

Output: <out>/<name>.npz with
  t, c_in, c_out (DG outlet curve), c_out_workbook (if available),
  z, C (c(z,t), shape Nt x Nz), Q (q*(z,t)), and all parameters.

Requires numpy (and openpyxl when reading the workbook).
"""

import argparse
import os
import time

import numpy as np
from numpy.polynomial import legendre as npleg

# ---------------------------------------------------------------------------
# Parameters of the simulated case study (Table S1 of the SI)
# ---------------------------------------------------------------------------
PARAMS = dict(
    L=25.0,          # column length [cm]
    v=0.2507,        # interstitial velocity [cm/s]
    eps=0.4,         # total porosity [-]
    D=0.087e-2,      # axial dispersion: 0.087 mm^2/s = 8.7e-4 cm^2/s
    T=600.0,         # final time [s] (the workbook data end at 600 s)
)
# Table S1 lists H2 = 2, but the workbook data (and Fig. 5b of the paper) are
# reproduced by H2 = 1.19.  Use --H2 2.0 to get the Table S1 value.
ISOTHERMS = {
    1: dict(H=1.0, b=0.1, p=+1),    # component 1, Langmuir
    2: dict(H=1.19, b=0.1, p=-1),   # component 2, anti-Langmuir
}

# workbook layout: (sheet, header row index, time col, c_in col, c_out col, component)
WORKBOOK_RUNS = {
    "train_c1_exp1": ("Training data - simulation", 2, 0, 1, 2, 1),
    "train_c1_exp2": ("Training data - simulation", 2, 0, 3, 4, 1),
    "train_c1_exp3": ("Training data - simulation", 2, 0, 5, 6, 1),
    "train_c2_exp1": ("Training data - simulation", 2, 8, 9, 10, 2),
    "train_c2_exp2": ("Training data - simulation", 2, 8, 11, 12, 2),
    "train_c2_exp3": ("Training data - simulation", 2, 8, 13, 14, 2),
    "test_c1":       ("Test data - simulation", 1, 0, 1, 2, 1),
    "test_c2":       ("Test data - simulation", 1, 4, 5, 6, 2),
}


# ---------------------------------------------------------------------------
# Isotherm and its inversion u -> c
# ---------------------------------------------------------------------------
def q_star(c, H, b, p):
    """Single-component (anti-)Langmuir isotherm."""
    return H * c / (1.0 + p * b * c)


def c_from_u(u, F, H, b, p):
    """Invert u = c + F*H*c/(1 + p*b*c) for the physical root.

    Rearranged:  p b c^2 + (1 + F H - p b u) c - u = 0.
    Cancellation-free root:  c = 2u / (B + sqrt(B^2 + 4 p b u)),
    with B = 1 + F H - p b u.  Valid for p = +1 and p = -1 and for b -> 0.
    """
    B = 1.0 + F * H - p * b * u
    disc = np.maximum(B * B + 4.0 * p * b * u, 0.0)
    return 2.0 * u / (B + np.sqrt(disc))


# ---------------------------------------------------------------------------
# Reference element: GLL nodes, orthonormal Legendre Vandermonde
# ---------------------------------------------------------------------------
def gll_nodes(N):
    """GLL nodes and weights on [-1, 1] for polynomial degree N."""
    PN = np.zeros(N + 1); PN[-1] = 1.0
    interior = npleg.legroots(npleg.legder(PN))
    r = np.concatenate(([-1.0], np.sort(interior), [1.0]))
    w = 2.0 / (N * (N + 1) * npleg.legval(r, PN) ** 2)
    return r, w


def vandermonde(N, r):
    """V_ij = P~_j(r_i) and its derivative, P~_j orthonormal Legendre."""
    r = np.asarray(r, float)
    V = np.zeros((len(r), N + 1)); Vr = np.zeros_like(V)
    for j in range(N + 1):
        cj = np.zeros(j + 1); cj[-1] = 1.0
        s = np.sqrt((2 * j + 1) / 2.0)
        V[:, j] = s * npleg.legval(r, cj)
        if j > 0:
            Vr[:, j] = s * npleg.legval(r, npleg.legder(cj))
    return V, Vr


class RefElement:
    def __init__(self, N):
        self.N = N
        self.r, self.w = gll_nodes(N)
        V, Vr = vandermonde(N, self.r)
        self.V = V
        self.Vinv = np.linalg.inv(V)
        self.Dr = Vr @ self.Vinv            # nodal derivative d/dr
        Minv = V @ V.T                      # inverse mass matrix
        self.liftL = Minv[:, 0]             # M^-1 e_left
        self.liftR = Minv[:, -1]            # M^-1 e_right

    def interp_matrix(self, rout):
        """Evaluate the nodal interpolant at reference points rout."""
        Vout, _ = vandermonde(self.N, rout)
        return Vout @ self.Vinv


# ---------------------------------------------------------------------------
# DG solver
# ---------------------------------------------------------------------------
class DGSolver:
    def __init__(self, comp, K=1000, N=3, params=PARAMS, isotherm=None,
                 penalty=1.0, cfl=0.3, cfl_diff=1.0, positivity=False):
        self.P = dict(params)
        self.iso = dict(isotherm if isotherm is not None else ISOTHERMS[comp])
        self.F = (1.0 - self.P["eps"]) / self.P["eps"]
        self.K, self.N = K, N
        self.ref = RefElement(N)
        self.h = self.P["L"] / K
        VX = np.linspace(0.0, self.P["L"], K + 1)
        # node coordinates, shape (N+1, K)
        self.x = VX[:-1][None, :] + 0.5 * (self.ref.r[:, None] + 1.0) * self.h
        self.penalty = penalty
        self.positivity = positivity
        v, D, h = self.P["v"], self.P["D"], self.h
        dt_conv = h / (v * (2 * N + 1))
        dt_diff = h * h / (D * (N + 1) ** 4) if D > 0 else np.inf
        # cfl_diff = 1.0 was verified to give the same result as 0.3 (to 6e-6)
        self.dt_max = min(cfl * dt_conv, cfl_diff * dt_diff)

    # ---- isotherm helpers ---------------------------------------------------
    def c_of_u(self, u):
        return c_from_u(u, self.F, **self.iso)

    # ---- one-sided DG derivatives (strong form with lifting) ---------------
    def d_minus(self, f, f_left_bc):
        """df/dz, face values taken from the LEFT neighbour (upwind for v > 0)."""
        fhatL = np.empty(self.K)
        fhatL[0] = f_left_bc
        fhatL[1:] = f[-1, :-1]
        return (2.0 / self.h) * (self.ref.Dr @ f
                                 - np.outer(self.ref.liftL, fhatL - f[0, :]))

    def d_plus(self, f, f_right_bc, left_face_value=None):
        """df/dz, face values taken from the RIGHT neighbour."""
        fhatR = np.empty(self.K)
        fhatR[-1] = f_right_bc
        fhatR[:-1] = f[0, 1:]
        out = self.ref.Dr @ f + np.outer(self.ref.liftR, fhatR - f[-1, :])
        if left_face_value is not None:
            out[:, 0] -= self.ref.liftL * (left_face_value - f[0, 0])
        return (2.0 / self.h) * out

    # ---- semi-discrete right-hand side du/dt ---------------------------------
    def rhs(self, u, c_in):
        v, D = self.P["v"], self.P["D"]
        c = self.c_of_u(u)
        dcdz = self.d_minus(c, c_in)            # upwind derivative = LDG gradient q
        out = -v * dcdz                         # convection
        if D > 0:
            q = dcdz
            # inlet: q-hat = q+ - (sigma/h)(c+ - c_in)   (Dirichlet penalty)
            qhat_in = q[0, 0] - self.penalty / self.h * (c[0, 0] - c_in)
            out += D * self.d_plus(q, 0.0, left_face_value=qhat_in)  # q = 0 at outlet
        return out

    # ---- Zhang-Shu positivity limiter on u -----------------------------------
    def limit(self, u):
        if not self.positivity:
            return u
        ubar = np.maximum(0.5 * (self.ref.w @ u), 0.0)
        umin = u.min(axis=0)
        theta = np.ones_like(ubar)
        bad = umin < 0.0
        theta[bad] = np.minimum(1.0, ubar[bad] / (ubar[bad] - umin[bad] + 1e-300))
        return ubar[None, :] + theta[None, :] * (u - ubar[None, :])

    # ---- time integration (SSP-RK3) -----------------------------------------
    def solve(self, inlet, t_out, z_field=None, verbose=True):
        """inlet: callable t -> c_in(t);  t_out: uniformly spaced output times."""
        t_out = np.asarray(t_out, float)
        dT = t_out[1] - t_out[0]
        nsub = int(np.ceil(dT / self.dt_max))
        dt = dT / nsub
        v = self.P["v"]
        u = np.zeros_like(self.x)
        c_out = np.zeros(len(t_out))
        m_in = m_out = 0.0

        if z_field is not None:
            z_field = np.asarray(z_field, float)
            kel = np.minimum((z_field / self.h).astype(int), self.K - 1)
            rloc = 2.0 * (z_field - kel * self.h) / self.h - 1.0
            Imat = self.ref.interp_matrix(rloc)
            C = np.zeros((len(t_out), len(z_field)))

        if verbose:
            print(f"  K={self.K}, N={self.N}, dt={dt:.3e} s, {nsub} steps per output")
        tic = time.time()
        t = 0.0
        for n in range(1, len(t_out)):
            for _ in range(nsub):
                cin0, cout0 = inlet(t), self.c_of_u(u[-1, -1])
                u1 = self.limit(u + dt * self.rhs(u, inlet(t)))
                u2 = self.limit(0.75 * u + 0.25 * (u1 + dt * self.rhs(u1, inlet(t + dt))))
                u = self.limit(u / 3.0 + 2.0 / 3.0 * (u2 + dt * self.rhs(u2, inlet(t + 0.5 * dt))))
                t += dt
                m_in += 0.5 * dt * v * (cin0 + inlet(t))
                m_out += 0.5 * dt * v * (cout0 + self.c_of_u(u[-1, -1]))
            c = self.c_of_u(u)
            c_out[n] = c[-1, -1]                 # last GLL node is exactly z = L
            if z_field is not None:
                C[n] = np.einsum("ij,ji->i", Imat, c[:, kel])
            if verbose and n % 100 == 0:
                print(f"    t = {t_out[n]:6.0f} s   ({time.time() - tic:6.1f} s wall)")

        retained = 0.5 * self.h * np.sum(self.ref.w @ u)
        res = dict(t=t_out, c_out=c_out, dt=dt, wall=time.time() - tic,
                   mass_error=(m_out + retained - m_in) / max(m_in, 1e-300))
        if z_field is not None:
            res.update(z=z_field, C=C, Q=q_star(C, **self.iso))
        return res


# ---------------------------------------------------------------------------
# Inlet signals
# ---------------------------------------------------------------------------
def read_workbook_run(xlsx, run):
    """Return (t, c_in, c_out_workbook, comp) for a named workbook run."""
    from openpyxl import load_workbook
    sheet, hrow, tc, cic, coc, comp = WORKBOOK_RUNS[run]
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    rows = list(wb[sheet].iter_rows(values_only=True))[hrow + 1:]

    def col(j):
        out = []
        for r in rows:
            x = r[j] if j < len(r) else None
            out.append(np.nan if (x is None or isinstance(x, str)) else float(x))
        return np.array(out)

    t, cin, cout = col(tc), col(cic), col(coc)
    m = ~np.isnan(t) & ~np.isnan(cin)
    return t[m], cin[m], np.nan_to_num(cout[m]), comp


def linear_inlet(t, c_in):
    """Piecewise-linear interpolant of a sampled inlet signal."""
    t = np.asarray(t, float); c_in = np.asarray(c_in, float)
    return lambda tt: float(np.interp(tt, t, c_in, right=c_in[-1]))


def pulse_inlet(c0, tau):
    """Ideal rectangular pulse (paper eq. 2)."""
    return lambda tt: c0 if tt <= tau else 0.0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def run_one(name, comp, inlet, t, c_in, c_out_wb, a):
    print(f"[{name}]  component {comp}  "
          f"(H={ISOTHERMS[comp]['H']}, b={ISOTHERMS[comp]['b']}, p={ISOTHERMS[comp]['p']:+d})")
    z_field = np.linspace(0.0, PARAMS["L"], a.Nz)
    res = DGSolver(comp, K=a.K, N=a.N, positivity=a.positivity).solve(inlet, t, z_field=z_field)
    print(f"  done in {res['wall']:.1f} s, mass error {res['mass_error']:.1e}, "
          f"outlet peak {res['c_out'].max():.4f}")
    if c_out_wb is not None:
        print(f"  relative L2 difference DG vs workbook (outlet): {rel_l2(res['c_out'], c_out_wb):.4f}")
    if a.check:
        half = DGSolver(comp, K=a.K // 2, N=a.N, positivity=a.positivity).solve(inlet, t, verbose=False)
        print(f"  resolution check: relative L2 difference K={a.K // 2} vs K={a.K}: "
              f"{rel_l2(half['c_out'], res['c_out']):.2e}")
    os.makedirs(a.out, exist_ok=True)
    save = dict(t=t, c_in=c_in, c_out=res["c_out"], z=res["z"], C=res["C"], Q=res["Q"],
                comp=comp, K=a.K, N=a.N, mass_error=res["mass_error"],
                **PARAMS, **ISOTHERMS[comp])
    if c_out_wb is not None:
        save["c_out_workbook"] = c_out_wb
    path = os.path.join(a.out, f"{name}.npz")
    np.savez_compressed(path, **save)
    print(f"  saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", default="data/workbook/training data for PINN.xlsx", help="PANACHE workbook (training data for PINN.xlsx)")
    ap.add_argument("--run", help="workbook run name, or 'all'")
    ap.add_argument("--comp", type=int, choices=[1, 2], help="component for an ideal pulse")
    ap.add_argument("--c0", type=float, help="pulse concentration [mg/mL]")
    ap.add_argument("--tau", type=float, help="pulse duration [s]")
    ap.add_argument("--name", default="pulse", help="output name for an ideal pulse")
    ap.add_argument("--K", type=int, default=1000, help="number of elements (reference 1000)")
    ap.add_argument("--N", type=int, default=3, help="polynomial degree (reference 3)")
    ap.add_argument("--Nz", type=int, default=201, help="z points in the saved field")
    ap.add_argument("--H2", type=float, default=None, help="override H2 (Table S1: 2.0)")
    ap.add_argument("--out", default="data/dg", help="output folder")
    ap.add_argument("--check", action="store_true", help="also run K/2 and compare")
    ap.add_argument("--positivity", action="store_true", help="switch on the positivity limiter")
    a = ap.parse_args()
    if a.H2 is not None:
        ISOTHERMS[2]["H"] = a.H2

    if a.run:
        if not a.xlsx:
            ap.error("--run needs --xlsx")
        names = list(WORKBOOK_RUNS) if a.run == "all" else [a.run]
        for name in names:
            t, cin, cout, comp = read_workbook_run(a.xlsx, name)
            run_one(name, comp, linear_inlet(t, cin), t, cin, cout, a)
    else:
        if a.comp is None or a.c0 is None or a.tau is None:
            ap.error("give either --run, or --comp, --c0 and --tau")
        t = np.arange(0.0, PARAMS["T"] + 0.5, 1.0)
        inlet = pulse_inlet(a.c0, a.tau)
        run_one(a.name, a.comp, inlet, t, np.array([inlet(x) for x in t]), None, a)


if __name__ == "__main__":
    main()
