"""
panache_pinn.py
===============
M1: reproduction of the isotherm-agnostic PANACHE PINN of
Subraveti, Li, Prasad & Rajendran, Ind. Eng. Chem. Res. 62 (2023) 5929-5944,
for the SINGLE-SOLUTE cases of the simulated (mixed Langmuir M1-type) study.

The same script also gives the baseline B1 (no physics) with --pde-weight 0.

What follows the paper (section 2)
----------------------------------
* one network per component, inputs (z, t, zeta) -> outputs (c, q*)       [eq. 4]
  zeta = the injection parameter varied in the case:
      component 1: injection time tau      (train 21.2, 44.3, 96.5 s; test 50 s)
      component 2: injection conc. c0      (train 0.7, 2.1, 3.4 mg/mL; test 1.5)
* scaling  c/c0, q*/c0 (per run), z/L, t/t0                                [eq. 6]
* residual  r = c_t + nu1 c_z - nu2 c_zz + nu3 q*_t                        [eq. 7]
      nu1 = v t0/L,  nu2 = D t0/L^2,  nu3 = (1 - eps)/eps
* loss per experiment k                                                     [eq. 5]
      (1/N0)[sum c(z,0)^2 + sum q*(z,0)^2]
    + (1/Nb)[sum (c(0,t) - c_in)^2 + lambda sum (c(L,t) - c_out)^2]
    + (1/Nr) sum r^2   at Nr = 5000 Latin-hypercube collocation points
  summed over the three training experiments
* 5 hidden layers x 100 tanh units, Xavier weights, L-BFGS full batch
  (here preceded by an Adam warm start)

Data
----
Reads data/dg/<run>.npz, which hold, on the workbook's time grid (0..600 s, 1 s):
  c_in            inlet signal (from the workbook)
  c_out_workbook  the paper's outlet curve (used for training by default)
  c_out, C        converged DG outlet curve and space-time field (evaluation)
--train-data dg trains on the DG outlet curves instead of the workbook's.

Outputs  (4_simulation_study/results/<tag>_comp<k>_<train-data>_seed<s>/)
-------
  metrics.json      relative L2 errors, isotherm recovery, mass balance, timings
  predictions.npz   predicted outlet curves and fields for every run
  model.pt          trained weights
  *.png             elution curves, space-time fields, isotherm, loss history

Usage (Windows PowerShell, from the repository root)
-----
  python 4_simulation_study/panache_pinn.py --comp 1 --quick              # 1-minute smoke test
  python 4_simulation_study/panache_pinn.py --comp 1                      # full M1 run
  python 4_simulation_study/panache_pinn.py --comp 1 --pde-weight 0           # B1: data-only baseline
  python 4_simulation_study/panache_pinn.py --comp 1 --adaptive               # M2: adaptive loss weights
  python 4_simulation_study/panache_pinn.py --comp 1 --q-model isotherm       # M3: isotherm network q* = c f(c)
  python 4_simulation_study/panache_pinn.py --comp 2 --seed 1
Press Ctrl+C during training to stop early: the model is still evaluated and saved.
"""

import argparse
import json
import os
import time

# Anaconda's numpy/scipy (MKL) and pip-installed PyTorch each ship Intel's OpenMP
# runtime (libiomp5md.dll on Windows); loading both aborts with "OMP: Error #15".
# This standard workaround lets them share one copy. It must be set before
# numpy or torch is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

RUNS = {
    1: (["train_c1_exp1", "train_c1_exp2", "train_c1_exp3"], "test_c1"),
    2: (["train_c2_exp1", "train_c2_exp2", "train_c2_exp3"], "test_c2"),
}
ZETA_SCALE = {1: 100.0, 2: 3.5}     # zeta = tau/100 s  or  c0/3.5 mg/mL  (both ~[0, 1])
C_REF = 3.5                          # mg/mL, largest injected concentration (M3 isotherm input)


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def rel_l2(pred, ref):
    return float(np.linalg.norm(pred - ref) / max(np.linalg.norm(ref), 1e-300))


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_run(data_dir, name, comp):
    d = np.load(os.path.join(data_dir, name + ".npz"))
    t, cin = d["t"].astype(float), d["c_in"].astype(float)
    c0 = float(cin.max())
    tau = trapz(cin, t) / c0                       # effective pulse length
    zeta = (tau if comp == 1 else c0) / ZETA_SCALE[comp]
    return dict(name=name, comp=comp, t=t, c_in=cin,
                c_out_workbook=d["c_out_workbook"].astype(float),
                c_out_dg=d["c_out"].astype(float),
                z=d["z"].astype(float), C_dg=d["C"].astype(float),
                c0=c0, tau=tau, zeta=zeta,
                iso=dict(H=float(d["H"]), b=float(d["b"]), p=float(d["p"])),
                P=dict(L=float(d["L"]), v=float(d["v"]), eps=float(d["eps"]),
                       D=float(d["D"]), T=float(t[-1])))


def coefficients(P):
    t0 = P["T"]
    return dict(nu1=P["v"] * t0 / P["L"], nu2=P["D"] * t0 / P["L"] ** 2,
                nu3=(1.0 - P["eps"]) / P["eps"])


def points(z, t, r):
    """Network input rows (z/L, t/t0, zeta, c0/C_REF) for run r.

    The 4th column is used only by the isotherm network of M3 (to turn c/c0 back
    into a physical concentration); the M1 network reads the first three columns.
    """
    z, t = np.broadcast_arrays(np.asarray(z, float), np.asarray(t, float))
    return np.column_stack([z.ravel(), t.ravel(),
                            np.full(z.size, r["zeta"]), np.full(z.size, r["c0"] / C_REF)])


def build_training_arrays(runs, train_data, n_colloc, n_ic, seed):
    """Stack the training points of all experiments (equal sizes per run)."""
    from scipy.stats import qmc
    T = runs[0]["P"]["T"]
    inlet_X, inlet_y, outlet_X, outlet_y, ic_X, col_X = [], [], [], [], [], []
    for k, r in enumerate(runs):
        tb = r["t"] / T
        inlet_X.append(points(0.0, tb, r))
        inlet_y.append(r["c_in"] / r["c0"])
        cout = r["c_out_workbook"] if train_data == "workbook" else r["c_out_dg"]
        outlet_X.append(points(1.0, tb, r))
        outlet_y.append(cout / r["c0"])
        ic_X.append(points(np.linspace(0.0, 1.0, n_ic), 0.0, r))
        lhs = qmc.LatinHypercube(d=2, seed=seed + k).random(n_colloc)   # (z, t) in [0,1]^2
        col_X.append(points(lhs[:, 0], lhs[:, 1], r))
    return dict(inlet_X=np.stack(inlet_X), inlet_y=np.stack(inlet_y),
                outlet_X=np.stack(outlet_X), outlet_y=np.stack(outlet_y),
                ic_X=np.stack(ic_X), col_X=np.stack(col_X))      # shapes (K, n, ...)


# ---------------------------------------------------------------------------
# evaluation (works with any predictor X -> (c_bar, q_bar), numpy in/out)
# ---------------------------------------------------------------------------
def evaluate(predict, runs, test_name):
    T, L = runs[0]["P"]["T"], runs[0]["P"]["L"]
    out = {}
    preds = {}
    for r in runs:
        tb = r["t"] / T
        c_out_b, _ = predict(points(1.0, tb, r))
        c_in_b, _ = predict(points(0.0, tb, r))
        Zg, Tg = np.meshgrid(r["z"] / L, tb)                      # (Nt, Nz)
        cg, qg = predict(points(Zg, Tg, r))
        C = cg.reshape(Zg.shape) * r["c0"]
        Q = qg.reshape(Zg.shape) * r["c0"]
        c_out = c_out_b * r["c0"]
        # isotherm recovery on all field points with c > 2% of c0
        H, b, p = r["iso"]["H"], r["iso"]["b"], r["iso"]["p"]
        m = C > 0.02 * r["c0"]
        q_true = H * C[m] / (1.0 + p * b * C[m])
        within5 = float(np.mean(np.abs(Q[m] - q_true) <= 0.05 * np.abs(q_true))) if m.any() else float("nan")
        out[r["name"]] = dict(
            split="test" if r["name"] == test_name else "train",
            c0=r["c0"], tau=r["tau"],
            relL2_outlet_vs_workbook=rel_l2(c_out, r["c_out_workbook"]),
            relL2_outlet_vs_dg=rel_l2(c_out, r["c_out_dg"]),
            relL2_field_vs_dg=rel_l2(C, r["C_dg"]),
            relL2_inlet=rel_l2(c_in_b * r["c0"], r["c_in"]),
            relL2_isotherm=rel_l2(Q[m], q_true) if m.any() else float("nan"),
            isotherm_within_5pct=within5,
            peak_pred=float(c_out.max()), peak_dg=float(r["c_out_dg"].max()),
            peak_workbook=float(r["c_out_workbook"].max()),
            mass_out_over_in=trapz(c_out, r["t"]) / trapz(r["c_in"], r["t"]),
        )
        preds[r["name"]] = dict(c_out=c_out, C=C, Q=Q)
    return out, preds


# ---------------------------------------------------------------------------
# PyTorch part
# ---------------------------------------------------------------------------
def make_model(width, depth, q_model="free", iso_width=32, iso_depth=2):
    """M1 ("free"):     (z, t, zeta) -> (c_bar, q_bar), q* an independent output (paper).
    M3 ("isotherm"): (z, t, zeta) -> c_bar, and q* = c * softplus(g(c)) with a small
                     isotherm network g of the PHYSICAL concentration c = c0 * c_bar.
                     q* then depends only on the local c (as any isotherm must),
                     q* >= 0 for c >= 0, and q*(0) = 0 (Stanley's design, one solute).
    Inputs x = (z/L, t/t0, zeta, c0/C_REF), each in [0, 1], mapped to [-1, 1]."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def mlp(n_in, n_out, w, d):
        layers = []
        for _ in range(d):
            layers += [nn.Linear(n_in, w), nn.Tanh()]
            n_in = w
        layers.append(nn.Linear(n_in, n_out))
        net = nn.Sequential(*layers)
        for mod in net:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_normal_(mod.weight)
                nn.init.zeros_(mod.bias)
        return net

    class PanacheNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_model = q_model
            self.net = mlp(3, 2 if q_model == "free" else 1, width, depth)
            if q_model == "isotherm":
                self.iso = mlp(1, 1, iso_width, iso_depth)

        def forward(self, x):
            out = self.net(2.0 * x[:, :3] - 1.0)
            if self.q_model == "free":
                return out
            c_bar = out[:, 0:1]
            c_phys = c_bar * x[:, 3:4]                    # c / C_REF
            q_bar = c_bar * F.softplus(self.iso(2.0 * c_phys - 1.0))
            return torch.cat([c_bar, q_bar], dim=1)

    return PanacheNet()


def train(args, runs_train, coef):
    import torch

    dtype = torch.float64 if args.double else torch.float32
    torch.set_default_dtype(dtype)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    A = build_training_arrays(runs_train, args.train_data, args.n_colloc, args.n_ic, args.seed)
    K = len(runs_train)
    tt = {k: torch.tensor(v, dtype=dtype) for k, v in A.items()}
    NX = tt["col_X"].shape[-1]
    col_flat = tt["col_X"].reshape(-1, NX)
    nu1, nu2, nu3 = coef["nu1"], coef["nu2"], coef["nu3"]
    model = make_model(args.width, args.depth, args.q_model, args.iso_width, args.iso_depth).to(dtype)
    params = [p for p in model.parameters()]
    # loss weights: fixed (paper: lambda on the outlet term) or adapted (M2)
    w = dict(ic=1.0, inlet=1.0, outlet=args.lam)

    def residual(X):
        X = X.clone().requires_grad_(True)
        out = model(X)
        c, q = out[:, 0:1], out[:, 1:2]
        gc = torch.autograd.grad(c, X, torch.ones_like(c), create_graph=True)[0]
        c_z, c_t = gc[:, 0:1], gc[:, 1:2]
        c_zz = torch.autograd.grad(c_z, X, torch.ones_like(c_z), create_graph=True)[0][:, 0:1]
        q_t = torch.autograd.grad(q, X, torch.ones_like(q), create_graph=True)[0][:, 1:2]
        return c_t + nu1 * c_z - nu2 * c_zz + nu3 * q_t

    def per_exp_mean(sq):                     # mean over points, summed over experiments
        return sq.reshape(K, -1).mean(dim=1).sum()

    def terms():
        """The unweighted loss terms (tensors), each a per-experiment mean summed over runs."""
        ic = model(tt["ic_X"].reshape(-1, NX))
        l_ic = per_exp_mean(ic[:, 0] ** 2) + per_exp_mean(ic[:, 1] ** 2)
        l_in = per_exp_mean((model(tt["inlet_X"].reshape(-1, NX))[:, 0] - tt["inlet_y"].reshape(-1)) ** 2)
        l_out = per_exp_mean((model(tt["outlet_X"].reshape(-1, NX))[:, 0] - tt["outlet_y"].reshape(-1)) ** 2)
        if args.pde_weight > 0:
            l_pde = per_exp_mean(residual(col_flat).reshape(-1) ** 2)
        else:
            l_pde = torch.zeros((), dtype=dtype)
        return dict(ic=l_ic, inlet=l_in, outlet=l_out, pde=l_pde)

    def weighted(T):
        return (w["ic"] * T["ic"] + w["inlet"] * T["inlet"] + w["outlet"] * T["outlet"]
                + args.pde_weight * T["pde"])

    def loss_parts():
        T = terms()
        return weighted(T), {k: v.item() for k, v in T.items()}

    def adapt_weights(T):
        """M2: learning-rate annealing of Wang, Teng & Perdikaris (SIAM J. Sci. Comput. 2021).
        lambda_hat_i = max|grad_theta L_pde| / mean|grad_theta L_i|     (--adapt-stat max, default)
                     mean|grad_theta L_pde| / mean|grad_theta L_i|    (--adapt-stat mean, milder),
        lambda_i <- (1 - alpha) lambda_i + alpha lambda_hat_i."""
        def grads(term):
            g = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
            return torch.cat([x.reshape(-1) for x in g if x is not None]).abs()
        g_pde = grads(args.pde_weight * T["pde"])
        g_ref = g_pde.max() if args.adapt_stat == "max" else g_pde.mean()
        for k in ("ic", "inlet", "outlet"):
            lam_hat = (g_ref / (grads(T[k]).mean() + 1e-12)).item()
            w[k] = (1.0 - args.adapt_alpha) * w[k] + args.adapt_alpha * lam_hat

    history = []
    tic = time.time()

    def log(phase, it, total, parts):
        history.append(dict(phase=phase, it=it, total=total.item(), **parts,
                            w_ic=w["ic"], w_inlet=w["inlet"], w_outlet=w["outlet"],
                            wall=time.time() - tic))
        wtxt = (f"  w=({w['ic']:.2g},{w['inlet']:.2g},{w['outlet']:.2g})" if args.adaptive else "")
        print(f"  {phase:5s} {it:6d}  loss {total.item():.3e}  "
              f"[ic {parts['ic']:.2e}  in {parts['inlet']:.2e}  out {parts['outlet']:.2e}  "
              f"pde {parts['pde']:.2e}]{wtxt}  {time.time() - tic:7.1f} s", flush=True)

    # --- Adam warm start (with adaptive weights for M2) ------------------------
    print(f"Adam: {args.adam} iterations, lr {args.lr}"
          + (f", adaptive weights every {args.adapt_every} it. (alpha {args.adapt_alpha})"
             if args.adaptive else ""))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    try:
        for it in range(1, args.adam + 1):
            opt.zero_grad()
            T = terms()
            if args.adaptive and args.pde_weight > 0 and (it == 1 or it % args.adapt_every == 0):
                adapt_weights(T)
            total = weighted(T)
            total.backward()
            opt.step()
            if it % args.log_every == 0 or it == 1:
                log("adam", it, total, {k: v.item() for k, v in T.items()})
    except KeyboardInterrupt:
        print("  Adam stopped by user")
    if args.adaptive:
        print(f"  weights frozen for L-BFGS: ic {w['ic']:.3g}, inlet {w['inlet']:.3g}, outlet {w['outlet']:.3g}")

    # --- L-BFGS ----------------------------------------------------------------
    if args.lbfgs > 0:
        print(f"L-BFGS: up to {args.lbfgs} iterations")
        opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=args.lbfgs,
                                max_eval=int(1.25 * args.lbfgs), history_size=50,
                                tolerance_grad=1e-9, tolerance_change=1e-12,
                                line_search_fn="strong_wolfe")
        calls = [0]

        def closure():
            opt.zero_grad()
            total, parts = loss_parts()
            total.backward()
            calls[0] += 1
            if calls[0] % args.log_every == 0 or calls[0] == 1:
                log("lbfgs", calls[0], total, parts)
            return total

        try:
            opt.step(closure)
        except KeyboardInterrupt:
            print("  L-BFGS stopped by user")

    total, parts = loss_parts()
    log("final", 0, total, parts)
    train_time = time.time() - tic

    # mean |residual| on fresh collocation points (physics fidelity)
    from scipy.stats import qmc
    fresh = []
    for k, r in enumerate(runs_train):
        lhs = qmc.LatinHypercube(d=2, seed=10_000 + k).random(2000)
        fresh.append(points(lhs[:, 0], lhs[:, 1], r))
    res_fresh = residual(torch.tensor(np.vstack(fresh), dtype=dtype)).abs().mean().item()

    def predict(X, chunk=50_000):
        cs, qs = [], []
        with torch.no_grad():
            for i in range(0, len(X), chunk):
                o = model(torch.tensor(X[i:i + chunk], dtype=dtype)).numpy()
                cs.append(o[:, 0]); qs.append(o[:, 1])
        return np.concatenate(cs).astype(float), np.concatenate(qs).astype(float)

    return model, predict, history, train_time, res_fresh, dict(w)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def make_figures(outdir, runs, preds, metrics, history, test_name, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. elution curves (test run large, training runs small)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    r = next(x for x in runs if x["name"] == test_name)
    ax = axes[0]
    ax.plot(r["t"], r["c_out_workbook"], color="tab:red", lw=2, label="Workbook (paper ED model)")
    ax.plot(r["t"], r["c_out_dg"], color="k", lw=1, label="DG (converged)")
    ax.plot(r["t"], preds[test_name]["c_out"], "--", color="tab:blue", lw=1.8, label=f"{tag} PINN")
    ax.set_title(f"Test run {test_name}: outlet  (rel. L2 vs workbook "
                 f"{metrics[test_name]['relL2_outlet_vs_workbook']:.3f})", fontsize=9)
    ax.set_xlabel("time (s)"); ax.set_ylabel("outlet concentration (mg/mL)"); ax.legend(fontsize=8)
    ax = axes[1]
    for x in runs:
        if x["name"] == test_name:
            continue
        line, = ax.plot(x["t"], x["c_out_workbook"], lw=2, alpha=0.5)
        ax.plot(x["t"], preds[x["name"]]["c_out"], "--", color=line.get_color(), lw=1.5)
    ax.set_title("Training runs: workbook (solid) vs PINN (dashed)", fontsize=9)
    ax.set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "elution.png"), dpi=150); plt.close(fig)

    # 2. space-time field of the test run: DG vs PINN vs |error|
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    zb, tb = r["z"] / r["P"]["L"], r["t"] / r["P"]["T"]
    for ax, F, title in [(axes[0], r["C_dg"] / r["c0"], "DG (converged)"),
                         (axes[1], preds[test_name]["C"] / r["c0"], f"{tag} PINN"),
                         (axes[2], np.abs(preds[test_name]["C"] - r["C_dg"]) / r["c0"], "|PINN - DG|")]:
        im = ax.pcolormesh(zb, tb, F, shading="auto", cmap="viridis",
                           vmin=0, vmax=1 if "|" not in title else None)
        ax.set_title(title, fontsize=9); ax.set_xlabel("z/L"); ax.set_ylabel("t/t0")
        fig.colorbar(im, ax=ax)
    fig.suptitle(f"{test_name}: c/c0 (field rel. L2 vs DG {metrics[test_name]['relL2_field_vs_dg']:.3f})",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "field_test.png"), dpi=150); plt.close(fig)

    # 3. inferred isotherm (outlet points of all runs, as in paper Fig. 5)
    fig, ax = plt.subplots(figsize=(5, 4))
    cmax = 0.0
    for x in runs:
        c, q = preds[x["name"]]["C"][:, -1], preds[x["name"]]["Q"][:, -1]
        m = c > 0.02 * x["c0"]
        ax.plot(c[m][::3], q[m][::3], "o", ms=3, mfc="none", label=x["name"])
        cmax = max(cmax, c[m].max() if m.any() else 0)
    iso = runs[0]["iso"]
    cc = np.linspace(0, cmax, 200)
    qq = iso["H"] * cc / (1 + iso["p"] * iso["b"] * cc)
    ax.plot(cc, qq, "k", lw=2, label=f"true (H={iso['H']}, b={iso['b']})")
    ax.fill_between(cc, 0.95 * qq, 1.05 * qq, color="k", alpha=0.15, label="+/-5%")
    ax.set_xlabel("fluid concentration c (mg/mL)"); ax.set_ylabel("solid concentration q* (mg/mL)")
    ax.legend(fontsize=7); ax.set_title("Inferred isotherm (outlet points)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "isotherm.png"), dpi=150); plt.close(fig)

    # 4. loss history
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.arange(len(history))
    for key in ["total", "ic", "inlet", "outlet", "pde"]:
        ys = [h[key] for h in history]
        if max(ys) > 0:
            ax.semilogy(xs, ys, label=key)
    ax.set_xlabel("log entry (Adam, then L-BFGS)")
    ax.legend(fontsize=8); ax.set_title("Loss history (Adam, then L-BFGS)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "loss.png"), dpi=150); plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp", type=int, choices=[1, 2], default=1)
    ap.add_argument("--data", default="data/dg", help="folder with the DG .npz files")
    ap.add_argument("--train-data", choices=["workbook", "dg"], default="workbook",
                    help="outlet curves used for training (paper: workbook)")
    ap.add_argument("--tag", default=None,
                    help="model label; default from the options: M1, M2, M3, M3A, B1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=100)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--n-colloc", type=int, default=5000, help="collocation points per experiment")
    ap.add_argument("--n-ic", type=int, default=101, help="initial-condition points per experiment")
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the outlet (elution) term")
    ap.add_argument("--pde-weight", type=float, default=1.0, help="0 gives the data-only baseline B1")
    ap.add_argument("--adam", type=int, default=5000, help="Adam iterations")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lbfgs", type=int, default=20000, help="max L-BFGS iterations")
    ap.add_argument("--q-model", choices=["free", "isotherm"], default="free",
                    help="free: q* is a network output (paper, M1); isotherm: q* = c*softplus(g(c)) (M3)")
    ap.add_argument("--iso-width", type=int, default=32, help="isotherm network width (M3)")
    ap.add_argument("--iso-depth", type=int, default=2, help="isotherm network hidden layers (M3)")
    ap.add_argument("--adaptive", action="store_true",
                    help="M2: adaptive loss weights during Adam (frozen for L-BFGS)")
    ap.add_argument("--adapt-every", type=int, default=10, help="weight update interval (M2)")
    ap.add_argument("--adapt-alpha", type=float, default=0.9, help="moving-average factor (M2)")
    ap.add_argument("--adapt-stat", choices=["max", "mean"], default="max",
                    help="M2 reference statistic of the PDE gradients: max (Wang et al.) or mean (milder)")
    ap.add_argument("--double", action="store_true", help="float64 instead of float32")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 1000 collocation points, 200 Adam + 100 L-BFGS iterations")
    ap.add_argument("--out", default="4_simulation_study/results")
    a = ap.parse_args()
    if a.quick:
        a.n_colloc, a.adam, a.lbfgs, a.log_every = 1000, 200, 100, 20

    train_names, test_name = RUNS[a.comp]
    runs = [load_run(a.data, n, a.comp) for n in train_names + [test_name]]
    runs_train = runs[:3]
    coef = coefficients(runs[0]["P"])
    if a.tag is None:
        if a.pde_weight == 0:
            a.tag = "B1" if a.q_model == "free" else "B1iso"
        elif a.q_model == "free":
            a.tag = ("M2" + ("mean" if a.adapt_stat == "mean" else "")) if a.adaptive else "M1"
        else:
            a.tag = ("M3A" + ("mean" if a.adapt_stat == "mean" else "")) if a.adaptive else "M3"
    tag = a.tag + ("-quick" if a.quick else "")
    outdir = os.path.join(a.out, f"{tag}_comp{a.comp}_{a.train_data}_seed{a.seed}")
    os.makedirs(outdir, exist_ok=True)

    print(f"{tag}: component {a.comp}, q-model {a.q_model}, adaptive weights {a.adaptive}, "
          f"PDE weight {a.pde_weight}, training on {a.train_data} outlet curves, seed {a.seed}")
    print(f"  nu1 = {coef['nu1']:.4f}, nu2 = {coef['nu2']:.4e}, nu3 = {coef['nu3']:.3f}")
    for r in runs:
        print(f"  {r['name']:14s} c0 = {r['c0']:.3f}  tau = {r['tau']:6.2f} s  zeta = {r['zeta']:.3f}")

    model, predict, history, train_time, res_fresh, weights = train(a, runs_train, coef)
    metrics, preds = evaluate(predict, runs, test_name)

    summary = dict(config=vars(a), coefficients=coef, train_time_s=train_time,
                   mean_abs_pde_residual_fresh=res_fresh, final_loss_weights=weights, runs=metrics)
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(os.path.join(outdir, "predictions.npz"),
                        **{f"{n}_{k}": v for n, d in preds.items() for k, v in d.items()})
    import torch
    torch.save(model.state_dict(), os.path.join(outdir, "model.pt"))
    with open(os.path.join(outdir, "history.json"), "w") as f:
        json.dump(history, f)
    make_figures(outdir, runs, preds, metrics, history, test_name, a.tag)

    print(f"\nTraining time {train_time:.0f} s, mean |PDE residual| on fresh points {res_fresh:.3e}")
    print(f"{'run':14s} {'split':5s} {'outlet/wb':>10s} {'outlet/DG':>10s} {'field/DG':>9s} "
          f"{'isotherm':>9s} {'within5%':>8s} {'mass':>6s}")
    for n, m in metrics.items():
        print(f"{n:14s} {m['split']:5s} {m['relL2_outlet_vs_workbook']:10.4f} {m['relL2_outlet_vs_dg']:10.4f} "
              f"{m['relL2_field_vs_dg']:9.4f} {m['relL2_isotherm']:9.4f} {m['isotherm_within_5pct']:8.2f} "
              f"{m['mass_out_over_in']:6.3f}")
    print(f"\nPaper (Subraveti et al. 2023), component {a.comp} test run: relative L2 = 0.04 "
          f"(space-time field, against its own 200-cell reference)")
    print(f"Results saved in {outdir}")


if __name__ == "__main__":
    main()
