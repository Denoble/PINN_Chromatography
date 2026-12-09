"""Model variants for open problems 1-3, judged against MEASURED Tröger's base curves only.

Models (all share the PANACHE network, inputs (z, t, zeta), L-BFGS-B, 5000 LHS collocation points per run):
  free     : PANACHE as published: outputs c and q*, q* unconstrained (team port of ChromPANACHE).
  langmuir : output c only; q* = H c / (1 + b c) with H > 0, b >= 0 FITTED (assumption: Langmuir, ED model).
  mono     : output c only; q*(c) = integral of a positive slope network, so q* is single-valued and increasing
             in c (assumption: ED model and a monotone single-component isotherm; inflections allowed).
  data     : output c only; data loss only, no mass-balance term (the data-only baseline).
--fit-dax makes the axial dispersion a FITTED parameter (initial value: released-code value for enantiomer 2).

Cases (measured, digitised by the paper's authors from Mihlbachler et al. 2002):
  oe7 : enantiomer 2, train OE5, OE6, OE8, test OE7 (released-code data and constants)
  oe3 : enantiomer 1, train OE1, OE2, OE4, test OE3 (workbook data; D_ax not published for this enantiomer,
        so it is either fitted (--fit-dax) or ASSUMED equal to the enantiomer 2 value)
Held-out runs are never used for training, weight selection or stopping; their error is only printed.

usage: python train_variants.py CASE MODEL [--fit-dax] [--seed S] [--threads N] [--minutes M]
"""
import argparse, json, time
from pathlib import Path
import numpy as np, openpyxl, torch
from scipy.optimize import minimize
from scipy.stats import qmc
import train_panache_torch as tp

OUT = Path(__file__).resolve().parent / "results" / "variants"
OUT.mkdir(parents=True, exist_ok=True)
L_CM, V_CM_MIN, EPS, DAX_E2 = 10.0, 1.964875841, 0.648, 0.1071   # released ChromPANACHE constants (enantiomer 2)


def load(case):
    if case == "oe7":
        train, test, coef, _ = tp.load("oe7")
        return train, test, 21.0
    # enantiomer 1 from the workbook: header row 2, time col 0, (inlet, outlet) column pairs
    wb = openpyxl.load_workbook(tp.XLSX, read_only=True, data_only=True)
    def grab(sheet, cols):
        rows = list(wb[sheet].iter_rows(values_only=True))   # header rows drop out: they hold text
        a = np.array([[float(r[j]) for j in cols] for r in rows
                      if all(isinstance(r[j], (int, float)) for j in cols)])
        return a.T
    runs = []
    for name, sheet, ci, co in [("OE1", "Training data - experiment", 1, 2), ("OE2", "Training data - experiment", 3, 4),
                                ("OE4", "Training data - experiment", 5, 6), ("OE3", "Test data - experiment", 1, 2)]:
        t, cin, cout = grab(sheet, [0, ci, co])
        c0 = cin.max()
        tau = (cin > c0 / 2).sum() * np.median(np.diff(t))   # injection time read from the inlet record
        runs.append(dict(name=name, t=t, cin=cin, cout=cout, c0=c0, zeta=tau / 2.0, tau_min=tau))
    T = max(r["t"].max() for r in runs)
    for r in runs:
        r["tau_n"] = r["t"] / T
    return runs[:3], runs[3], T


class Slope(torch.nn.Module):
    """Positive isotherm slope dq*/dc as a function of c (g/L)."""
    def __init__(self, cmax, init=4.0):
        super().__init__()
        self.cmax = cmax
        self.net = torch.nn.Sequential(torch.nn.Linear(1, 20), torch.nn.Tanh(), torch.nn.Linear(20, 20),
                                       torch.nn.Tanh(), torch.nn.Linear(20, 1))
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01); self.net[-1].bias.fill_(float(np.log(np.expm1(init))))

    def forward(self, c):
        return torch.nn.functional.softplus(self.net(c / self.cmax))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["oe7", "oe3"])
    ap.add_argument("model", choices=["free", "langmuir", "mono", "data"])
    ap.add_argument("--fit-dax", action="store_true")
    ap.add_argument("--iters", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=150)
    a = ap.parse_args()
    tag = f"{a.case}_{a.model}{'_fitD' if a.fit_dax else ''}_seed{a.seed}"
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    train, test, T = load(a.case)
    k1, k3 = V_CM_MIN * T / L_CM, (1 - EPS) / EPS
    width = 50
    nout = 2 if a.model == "free" else 1

    z = np.linspace(0, 1, 101)
    def col(zz, tt, w):
        zz, tt = np.broadcast_arrays(zz, tt)
        return torch.tensor(np.c_[zz, tt, np.full(zz.shape, w)], dtype=torch.float32)
    f32 = lambda x: torch.tensor(x, dtype=torch.float32)[:, None]
    zetas = [r["zeta"] for r in train + [test]]
    lo, hi = np.array([0, 0, min(zetas)]), np.array([1, train[0]["tau_n"].max(), max(zetas)])
    net = tp.Net([3] + [width] * 5 + [nout], lo, hi)
    cmax = max(r["c0"] for r in train)
    # starting Henry constant from the least-loaded TRAINING run: t_peak ~ t_void (1 + F H) + tau/2 (start value only)
    r0 = min(train, key=lambda r: r["c0"] * r["zeta"])
    tau0 = (r0["cin"] > r0["c0"] / 2).sum() * float(np.median(np.diff(r0["t"])))
    H0 = max(0.2, ((r0["t"][r0["cout"].argmax()] - tau0 / 2) / (L_CM / V_CM_MIN) - 1) / ((1 - EPS) / EPS))

    # physical parameters (all positive through softplus/exp)
    sp_inv = lambda v: float(np.log(np.expm1(v)))
    extra = torch.nn.ParameterDict()
    if a.fit_dax:
        extra["logD"] = torch.nn.Parameter(torch.tensor(float(np.log(DAX_E2))))
    if a.model == "langmuir":
        extra["logH"] = torch.nn.Parameter(torch.tensor(float(np.log(H0))))
        extra["b_raw"] = torch.nn.Parameter(torch.tensor(sp_inv(0.05)))
    slope = Slope(cmax, init=H0) if a.model == "mono" else None

    def dax():
        return torch.exp(extra["logD"]) if a.fit_dax else torch.tensor(DAX_E2)

    def iso_slope(c):            # dq*/dc at dimensional c (g/L), c clipped at 0 for the isotherm only
        c = c.clamp(min=0)
        if a.model == "langmuir":
            H, b = torch.exp(extra["logH"]), torch.nn.functional.softplus(extra["b_raw"])
            return H / (1 + b * c) ** 2
        return slope(c)

    data = []
    for k, r in enumerate(train):
        t, w = r["tau_n"], r["zeta"]
        X0, Xl, Xr = col(z, t[0], w), col(0.0, t, w), col(1.0, t, w)
        lhs = qmc.LatinHypercube(2, seed=a.seed + k).random(5000) * (hi[:2] - lo[:2])
        Xc = torch.cat([col(lhs[:, 0], lhs[:, 1], w), X0, Xl, Xr])
        data.append((X0, Xl, Xr, Xc, f32(r["cin"] / r["c0"]), f32(r["cout"] / r["c0"]), r["c0"]))

    def parts():
        init = inlet = outlet = pde = torch.tensor(0.0)
        k2 = dax() * T / L_CM ** 2
        for X0, Xl, Xr, Xc, yl, yr, c0 in data:
            u0 = net(X0)
            init = init + (u0 ** 2).mean(0).sum()
            inlet = inlet + ((net(Xl)[:, :1] - yl) ** 2).mean()
            outlet = outlet + ((net(Xr)[:, :1] - yr) ** 2).mean()
            if a.model == "data":
                continue
            u, uz, ut, uzz = net.with_derivs(Xc)
            if a.model == "free":
                res = ut[:, 0] + k1 * uz[:, 0] - k2 * uzz[:, 0] + k3 * ut[:, 1]
            else:
                res = ut[:, 0] * (1 + k3 * iso_slope(c0 * u[:, :1])[:, 0]) + k1 * uz[:, 0] - k2 * uzz[:, 0]
            pde = pde + (res ** 2).mean()
        return init, inlet, outlet, pde

    P = list(net.parameters()) + list(extra.parameters()) + (list(slope.parameters()) if slope else [])
    def setp(x):
        i = 0
        with torch.no_grad():
            for p in P:
                n = p.numel(); p.copy_(torch.from_numpy(x[i:i + n].astype(np.float32)).view_as(p)); i += n
    last, hist, t0 = {}, [], time.time()
    def fun(x):
        setp(x)
        for p in P:
            p.grad = None
        terms = parts(); loss = sum(terms); loss.backward()
        last["v"] = [float(v.detach()) for v in terms]
        g = [p.grad.numpy().ravel() if p.grad is not None else np.zeros(p.numel(), np.float32) for p in P]
        return loss.item(), np.concatenate(g).astype(np.float64)

    def isotherm(c):
        """q*(c) in g/L on a grid (model's own isotherm; None for free/data)."""
        if a.model in ("free", "data"):
            return None
        cc = torch.tensor(c, dtype=torch.float32)[:, None]
        with torch.no_grad():
            s = iso_slope(cc)[:, 0].numpy()
        return np.concatenate([[0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(c))])

    def save():
        Tt, Z = test["tau_n"], z
        Xg = torch.tensor(np.c_[np.tile(Z, len(Tt)), np.repeat(Tt, len(Z)), np.full(len(Tt) * len(Z), test["zeta"])],
                          dtype=torch.float32)
        cgrid = np.linspace(0, 1.05 * max(r["c0"] for r in train + [test]), 400)
        qgrid = isotherm(cgrid)
        with torch.no_grad():
            U = torch.cat([net(c) for c in Xg.split(20000)]).numpy().reshape(len(Tt), len(Z), nout) * test["c0"]
            outs = {}
            for r in train + [test]:
                u = net(col(1.0, r["tau_n"], r["zeta"])).numpy() * r["c0"]
                outs[r["name"] + "_pred_c"], outs[r["name"] + "_data"], outs[r["name"] + "_t"] = u[:, 0], r["cout"], r["t"]
                outs[r["name"] + "_cin"] = r["cin"]
        C = U[..., 0]
        Q = U[..., 1] if nout == 2 else (np.interp(np.clip(C, 0, None), cgrid, qgrid) if qgrid is not None else np.zeros_like(C))
        pc = outs[test["name"] + "_pred_c"]
        l2 = np.linalg.norm(pc - test["cout"]) / np.linalg.norm(test["cout"])
        params = {"D_ax_cm2_min": float(dax()), "D_ax_status": "fitted" if a.fit_dax else
                  ("released-code value (fitted by original authors)" if a.case == "oe7" else "assumed (enantiomer 2 value)")}
        if a.model == "langmuir":
            params.update(H=float(torch.exp(extra["logH"])), b_L_per_g=float(torch.nn.functional.softplus(extra["b_raw"])))
        params["N_apparent"] = V_CM_MIN * L_CM / (2 * params["D_ax_cm2_min"])
        np.savez_compressed(OUT / f"{tag}.npz", C=C, Q=Q, z=Z, t=test["t"], history=np.array(hist),
                            rel_l2_outlet=l2, iters=len(hist), wall_s=time.time() - t0, test_name=test["name"],
                            cgrid=cgrid, qgrid=qgrid if qgrid is not None else np.full_like(cgrid, np.nan),
                            params=json.dumps(params), train_names=[r["name"] for r in train], **outs)
        return l2, params

    class Stop(Exception): pass
    best = {}
    def cb(xk):
        best["x"] = xk.copy()
        hist.append(list(last["v"]))
        n = len(hist)
        if n % 500 == 0:
            setp(xk); l2, params = save()
            print(f"it {n} loss {sum(hist[-1]):.3e} heldout_outlet_L2 {l2:.4f} (printed only) "
                  f"D {params['D_ax_cm2_min']:.4f} t {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > a.minutes * 60:
            raise Stop
    x = np.concatenate([p.detach().numpy().ravel() for p in P]).astype(np.float64)
    best["x"] = x
    try:
        res = minimize(fun, x, jac=True, method="L-BFGS-B", callback=cb,
                       options=dict(maxiter=a.iters, maxfun=a.iters, maxcor=50, maxls=50,
                                    ftol=np.finfo(float).eps, gtol=1e-5))
        best["x"], msg = res.x, str(res.message)
    except Stop:
        msg = "wall-clock cap"
    setp(best["x"]); l2, params = save()
    torch.save({"net": net.state_dict(), "extra": extra.state_dict(),
                "slope": slope.state_dict() if slope else None}, OUT / f"{tag}.pt")
    print(f"DONE {tag}: {msg}; iterations {len(hist)}; final loss {sum(hist[-1]):.3e}; "
          f"held-out outlet rel L2 {l2:.4f}; params {json.dumps(params)}", flush=True)


if __name__ == "__main__":
    main()
