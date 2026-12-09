"""PyTorch/CPU port of ChromPANACHE (trainfcn.m + TrainPANACHE.py, (c) 2023 A. Rajendran, GPL-3.0).

Same network, loss and SciPy L-BFGS-B optimiser as the released code. Differences:
  * trainfcn.m data preparation is done here (SciPy LHS replaces MATLAB lhsdesign);
  * derivatives are propagated analytically instead of by tf.gradients;
  * random initialisation cannot match TensorFlow's, so numbers will not be identical.
Cases: oe7 (the released example), sim_c1, sim_c2 (workbook; 5 x 100 units as in the paper).
usage: python train_panache_torch.py CASE [--iters N] [--seed S]
"""
import argparse, time
from pathlib import Path
import numpy as np, scipy.io, openpyxl, torch
from scipy.optimize import minimize
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
XLSX = ROOT / "training data for PINN.xlsx"
if not XLSX.exists():
    XLSX = next(ROOT.rglob("training data for PINN.xlsx"))

# sheet, header row, time col, inlet col, outlet col
SIM = {"sim_c1": dict(train=[(1, 2), (3, 4), (5, 6)], tcol=0, test=(0, 1, 2)),
       "sim_c2": dict(train=[(9, 10), (11, 12), (13, 14)], tcol=8, test=(4, 5, 6))}


def sheet(name, hrow, cols):
    ws = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)[name]
    rows = list(ws.iter_rows(values_only=True))[hrow + 1:]
    a = np.array([[np.nan if r[j] is None else float(r[j]) for j in cols] for r in rows])
    return a[~np.isnan(a).any(axis=1)].T


def load(case):
    """Return (training runs, test run, PDE coefficients, layers). Each run: t, cin, cout, c0, zeta."""
    if case == "oe7":
        mat = ROOT / "ChromPANACHE/train_data.mat"
        if not mat.exists():   # repository layout: the same file is kept in data/real/source/ (path added when merged)
            mat = ROOT / "data/real/source/ChromPANACHE_train_data.mat"
        m = scipy.io.loadmat(mat, squeeze_me=True, struct_as_record=False)
        cin = np.array([1.30825, 2.6165, 3.92475, 5.233])
        runs = [dict(name=f"OE{j+5}", t=m["t"], cin=getattr(m["csolin"], f"exp{j+1}"),
                     cout=getattr(m["csolout"], f"exp{j+1}"), c0=cin[j], zeta=cin[j] / cin[-1])
                for j in range(4)]
        L, v, T, D, eps = 10.0, 1.964875841, 21.0, 0.1071, 0.648
        train, test, width = [runs[0], runs[1], runs[3]], runs[2], 50
    else:
        s = SIM[case]
        def run(name, sh, hrow, tc, ic, oc):
            t, ci, co = sheet(sh, hrow, [tc, ic, oc])
            return dict(name=name, t=t, cin=ci, cout=co, c0=ci.max())
        train = [run(f"train{k+1}", "Training data - simulation", 2, s["tcol"], *ic) for k, ic in enumerate(s["train"])]
        test = run("test", "Test data - simulation", 1, *s["test"])
        for r in train + [test]:   # varied injection parameter: duration (c1) or concentration (c2)
            r["zeta"] = (r["cin"] > r["c0"] / 2).sum() / 100.0 if case == "sim_c1" else r["c0"] / 3.5
        L, v, T, D, eps, width = 25.0, 0.2507, 600.0, 8.7e-4, 0.4, 100
    coef = (v * T / L, D * T / L**2, (1 - eps) / eps)
    for r in train + [test]:
        r["tau_n"] = r["t"] / T
    return train, test, coef, [3] + [width] * 5 + [2]


class Net(torch.nn.Module):
    def __init__(self, layers, lo, hi):
        super().__init__()
        self.W, self.b = torch.nn.ParameterList(), torch.nn.ParameterList()
        for i, o in zip(layers[:-1], layers[1:]):
            s = np.sqrt(2 / (i + o))
            self.W.append(torch.nn.Parameter(torch.nn.init.trunc_normal_(torch.empty(i, o), std=s, a=-2*s, b=2*s)))
            self.b.append(torch.nn.Parameter(torch.randn(1, o)))
        self.lo, self.sc = torch.tensor(lo, dtype=torch.float32), torch.tensor(2 / (hi - lo), dtype=torch.float32)

    def forward(self, X):
        h = (X - self.lo) * self.sc - 1
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = torch.tanh(h @ W + b)
        return h @ self.W[-1] + self.b[-1]

    def with_derivs(self, X):
        """outputs, d/dz, d/dt, d2/dz2 in one forward pass."""
        h = (X - self.lo) * self.sc - 1
        hz = torch.zeros_like(X); hz[:, 0] = self.sc[0]
        ht = torch.zeros_like(X); ht[:, 1] = self.sc[1]
        hzz = torch.zeros_like(X)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h, hz, ht, hzz = torch.tanh(h @ W + b), hz @ W, ht @ W, hzz @ W
            d = 1 - h * h
            h, hz, ht, hzz = h, d * hz, d * ht, d * hzz - 2 * h * d * hz * hz
        W, b = self.W[-1], self.b[-1]
        return h @ W + b, hz @ W, ht @ W, hzz @ W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["oe7", "sim_c1", "sim_c2"])
    ap.add_argument("--iters", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--minutes", type=float, default=1e9, help="wall-clock cap")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
    train, test, (k1, k2, k3), layers = load(a.case)

    z = np.linspace(0, 1, 101)
    def col(zz, tt, w):
        zz, tt = np.broadcast_arrays(zz, tt)
        return torch.tensor(np.c_[zz, tt, np.full(zz.shape, w)], dtype=torch.float32)
    f32 = lambda x: torch.tensor(x, dtype=torch.float32)[:, None]
    zetas = [r["zeta"] for r in train + [test]]
    lo, hi = np.array([0, 0, min(zetas)]), np.array([1, train[0]["tau_n"].max(), max(zetas)])
    net = Net(layers, lo, hi)
    data = []
    for k, r in enumerate(train):
        t, w = r["tau_n"], r["zeta"]
        X0, Xl, Xr = col(z, t[0], w), col(0.0, t, w), col(1.0, t, w)
        lhs = qmc.LatinHypercube(2, seed=a.seed + k).random(5000) * (hi[:2] - lo[:2])
        Xc = torch.cat([col(lhs[:, 0], lhs[:, 1], w), X0, Xl, Xr])
        data.append((X0, Xl, Xr, Xc, f32(r["cin"] / r["c0"]), f32(r["cout"] / r["c0"])))

    def parts():
        init = inlet = outlet = pde = 0
        for X0, Xl, Xr, Xc, yl, yr in data:
            u0 = net(X0)
            init = init + (u0[:, 0]**2).mean() + (u0[:, 1]**2).mean()
            inlet = inlet + ((net(Xl)[:, :1] - yl)**2).mean()
            outlet = outlet + ((net(Xr)[:, :1] - yr)**2).mean()
            _, uz, ut, uzz = net.with_derivs(Xc)
            res = ut[:, 0] + k1 * uz[:, 0] - k2 * uzz[:, 0] + k3 * ut[:, 1]
            pde = pde + (res**2).mean()
        return init, inlet, outlet, pde

    P = list(net.parameters())
    def setp(x):
        i = 0
        with torch.no_grad():
            for p in P:
                n = p.numel(); p.copy_(torch.from_numpy(x[i:i+n].astype(np.float32)).view_as(p)); i += n
    last, hist, t0 = {}, [], time.time()
    def fun(x):
        setp(x); net.zero_grad(set_to_none=True)
        terms = parts(); loss = sum(terms); loss.backward()
        last["v"] = [float(v.detach()) for v in terms]
        return loss.item(), np.concatenate([p.grad.numpy().ravel() for p in P]).astype(np.float64)

    def save():
        T, Z = test["tau_n"], z
        Xg = torch.tensor(np.c_[np.tile(Z, len(T)), np.repeat(T, len(Z)), np.full(len(T)*len(Z), test["zeta"])], dtype=torch.float32)
        with torch.no_grad():
            U = torch.cat([net(c) for c in Xg.split(20000)]).numpy().reshape(len(T), len(Z), 2) * test["c0"]
            outs = {}
            for r in train + [test]:
                u = net(col(1.0, r["tau_n"], r["zeta"])).numpy() * r["c0"]
                outs[r["name"] + "_pred_c"], outs[r["name"] + "_pred_q"] = u[:, 0], u[:, 1]
                outs[r["name"] + "_data"], outs[r["name"] + "_t"] = r["cout"], r["t"]
        c = outs["test_pred_c" if a.case != "oe7" else "OE7_pred_c"]
        l2 = np.linalg.norm(c - test["cout"]) / np.linalg.norm(test["cout"])
        np.savez_compressed(OUT / f"{a.case}_seed{a.seed}.npz", C=U[..., 0], Q=U[..., 1], z=Z, t=test["t"],
                            history=np.array(hist), rel_l2_outlet=l2, iters=len(hist),
                            wall_s=time.time() - t0, test_name=test["name"], **outs)
        return l2

    class Stop(Exception): pass
    def cb(x):
        hist.append(list(last["v"]))
        n = len(hist)
        if n % 500 == 0:
            setp(x); l2 = save()
            print(f"it {n} loss {sum(hist[-1]):.3e} test_outlet_L2 {l2:.4f} t {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > a.minutes * 60:
            raise Stop
    x = np.concatenate([p.detach().numpy().ravel() for p in P]).astype(np.float64)
    best = {"x": x}
    def cb2(xk):
        best["x"] = xk.copy(); cb(xk)
    try:
        res = minimize(fun, x, jac=True, method="L-BFGS-B", callback=cb2,
                       options=dict(maxiter=a.iters, maxfun=a.iters, maxcor=50, maxls=50, ftol=np.finfo(float).eps, gtol=1e-5))
        best["x"], msg = res.x, str(res.message)
    except Stop:
        msg = "wall-clock cap"
    setp(best["x"]); l2 = save()
    torch.save(net.state_dict(), OUT / f"{a.case}_seed{a.seed}.pt")
    print(f"DONE {a.case}: {msg}; iterations {len(hist)}; final loss {sum(hist[-1]):.3e}; test outlet rel L2 {l2:.4f}", flush=True)


if __name__ == "__main__":
    main()
