"""
real_pinn.py
============
PINNs trained on REAL measured chromatograms: pure enantiomers of Troeger's base on
Chiralpak AD (Mihlbachler et al. 2002), the experimental case study of Subraveti et al. (2023).
Same formulation, loss and optimiser as the simulation study (4_simulation_study/panache_pinn.py); only the
data, the column and the isotherm models differ.

Models (--model), all with the same network for the concentration c(z, t, zeta):
  data       B1: no physics (PDE weight 0); c and q* are free outputs
  free       M1: the paper's PANACHE formulation; q* is a second, free network output
  langmuir   q* = H c / (1 + b c); H, b learned (an assumed isotherm formula)
  monotone   q*(c) = integral_0^c s(c') dc', s > 0 a small network (q* increasing in c, no formula)
  m3         M3: q* = c * softplus(g(c)), g a small network (our constraint; no formula)
--fit-D also learns the apparent dispersion D (initialised at the published 0.1071 cm^2/min);
otherwise D is fixed at the published value.

Default tags: B1, M1, LANG, MONO, M3, with a "D" suffix when D is fitted (M1D, LANGD, MONOD, M3D).

Initialisation of the isotherm models: the Henry constant (low-concentration slope) starts at a
value estimated from the peak times of the TRAINING runs (realdata.henry_from_retention), the same
for langmuir, monotone and m3. --henry-init none starts the isotherm networks at softplus(0) = 0.69.

Evaluation (all against measurements; the test run is never used in training):
  outlet relative L2 error of every run against its measured chromatogram (test: OE3 or OE7)
  learned isotherm against the independently MEASURED isotherm points (Fig. 10 of the paper):
      relative L2 error, share within 5 % and 10 %
  isotherm spread: how far the predicted q* is from a single curve (0 for a true isotherm)
  dispersion D and the plate number N = u L/(2 D) it implies

Outputs (5_real_data_study/results/<TAG>_e<enantiomer>_seed<seed>/):
  metrics.json, history.json, curves.npz (outlet curves, isotherm cloud: small, committed),
  model.pt (not committed), elution.png, isotherm.png, loss.png

Usage (from the repository root)
-----
  python 5_real_data_study/real_pinn.py --enant 2 --model free --quick         # 1-2 minute smoke test
  python 5_real_data_study/real_pinn.py --enant 2 --model m3 --fit-D --seed 0  # one full run
"""
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # Windows: MKL + PyTorch OpenMP clash

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from realdata import (C_REF, build_training_arrays, coefficients, evaluate, henry_from_retention,  # noqa: E402
                      load_real, plates, points)

TAGS = {"data": "B1", "free": "M1", "langmuir": "LANG", "monotone": "MONO", "m3": "M3"}


# ----------------------------------------------------------------------------- model
def make_model(args, D0, H0):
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

    def inv_softplus(y):
        return math.log(math.expm1(y))

    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(args.quad)        # on [-1, 1]
    gl_s = torch.tensor(0.5 * (gl_nodes + 1.0))                               # on [0, 1]
    gl_w = torch.tensor(0.5 * gl_weights)

    class RealPINN(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = args.model
            free_q = self.kind in ("data", "free")
            self.net = mlp(3, 2 if free_q else 1, args.width, args.depth)
            if self.kind == "langmuir":
                self.rawH = nn.Parameter(torch.tensor(inv_softplus(H0)))
                self.rawb = nn.Parameter(torch.tensor(inv_softplus(0.01)))
            elif self.kind in ("monotone", "m3"):
                self.iso = mlp(1, 1, args.iso_width, args.iso_depth)
                if args.henry_init == "retention":
                    nn.init.constant_(self.iso[-1].bias, inv_softplus(H0))
            self.logD = nn.Parameter(torch.tensor(math.log(D0)), requires_grad=args.fit_D)

        def D(self):
            return torch.exp(self.logD)

        def isotherm(self, c):
            """q*(c) in g/L for a physical concentration c in g/L (constrained models only)."""
            if self.kind == "langmuir":
                H, b = F.softplus(self.rawH), F.softplus(self.rawb)
                return H * c / (1.0 + b * c)
            if self.kind == "m3":
                return c * F.softplus(self.iso(2.0 * c / C_REF - 1.0))
            if self.kind == "monotone":                       # c * sum_i w_i s(c s_i) = int_0^c s
                cs = c * gl_s.to(c.dtype).view(1, -1)         # (n, quad)
                s = F.softplus(self.iso((2.0 * cs / C_REF - 1.0).reshape(-1, 1))).view_as(cs)
                return c * (s * gl_w.to(c.dtype).view(1, -1)).sum(dim=1, keepdim=True)
            raise ValueError(self.kind)

        def forward(self, x):
            out = self.net(2.0 * x[:, :3] - 1.0)
            if self.kind in ("data", "free"):
                return out
            c_bar = out[:, 0:1]
            c0 = x[:, 3:4]
            q_bar = self.isotherm(c_bar * c0) / c0
            return torch.cat([c_bar, q_bar], dim=1)

    return RealPINN()


# ----------------------------------------------------------------------------- training
def train(args, runs, P, H0):
    import torch

    dtype = torch.float64 if args.double else torch.float32
    torch.set_default_dtype(dtype)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    A = build_training_arrays(runs, P, args.n_colloc, args.n_ic, args.seed)
    K = A["inlet_X"].shape[0]
    tt = {k: torch.tensor(v, dtype=dtype) for k, v in A.items()}
    NX = tt["col_X"].shape[-1]
    col_flat = tt["col_X"].reshape(-1, NX)
    coef = coefficients(P)
    nu1, nu3 = coef["nu1"], coef["nu3"]
    d_scale = P["T"] / P["L"] ** 2                         # nu2 = D * d_scale
    model = make_model(args, P["D"], H0).to(dtype)
    params = [p for p in model.parameters() if p.requires_grad]

    def residual(X):
        X = X.clone().requires_grad_(True)
        out = model(X)
        c, q = out[:, 0:1], out[:, 1:2]
        gc = torch.autograd.grad(c, X, torch.ones_like(c), create_graph=True)[0]
        c_z, c_t = gc[:, 0:1], gc[:, 1:2]
        c_zz = torch.autograd.grad(c_z, X, torch.ones_like(c_z), create_graph=True)[0][:, 0:1]
        q_t = torch.autograd.grad(q, X, torch.ones_like(q), create_graph=True)[0][:, 1:2]
        return c_t + nu1 * c_z - model.D() * d_scale * c_zz + nu3 * q_t

    def per_exp_mean(sq):
        return sq.reshape(K, -1).mean(dim=1).sum()

    def terms():
        ic = model(tt["ic_X"].reshape(-1, NX))
        l_ic = per_exp_mean(ic[:, 0] ** 2) + per_exp_mean(ic[:, 1] ** 2)
        l_in = per_exp_mean((model(tt["inlet_X"].reshape(-1, NX))[:, 0] - tt["inlet_y"].reshape(-1)) ** 2)
        l_out = per_exp_mean((model(tt["outlet_X"].reshape(-1, NX))[:, 0] - tt["outlet_y"].reshape(-1)) ** 2)
        if args.pde_weight > 0:
            l_pde = per_exp_mean(residual(col_flat).reshape(-1) ** 2)
        else:
            l_pde = torch.zeros((), dtype=dtype)
        return dict(ic=l_ic, inlet=l_in, outlet=l_out, pde=l_pde)

    def total(T):
        return T["ic"] + T["inlet"] + args.lam * T["outlet"] + args.pde_weight * T["pde"]

    history, tic = [], time.time()

    def log(phase, it, tot, T):
        parts = {k: v.item() for k, v in T.items()}
        history.append(dict(phase=phase, it=it, total=tot.item(), **parts, D=model.D().item(),
                            wall=time.time() - tic))
        print(f"  {phase:5s} {it:6d}  loss {tot.item():.3e}  [ic {parts['ic']:.2e}  in {parts['inlet']:.2e}  "
              f"out {parts['outlet']:.2e}  pde {parts['pde']:.2e}]  D {model.D().item():.4f}  "
              f"{time.time() - tic:7.1f} s", flush=True)

    print(f"Adam: {args.adam} iterations, lr {args.lr}")
    opt = torch.optim.Adam(params, lr=args.lr)
    try:
        for it in range(1, args.adam + 1):
            opt.zero_grad()
            T = terms()
            tot = total(T)
            tot.backward()
            opt.step()
            if it % args.log_every == 0 or it == 1:
                log("adam", it, tot, T)
    except KeyboardInterrupt:
        print("  Adam stopped by user")

    if args.lbfgs > 0:
        print(f"L-BFGS: up to {args.lbfgs} iterations")
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=args.lbfgs, max_eval=int(1.25 * args.lbfgs),
                                history_size=50, tolerance_grad=1e-9, tolerance_change=1e-12,
                                line_search_fn="strong_wolfe")
        calls = [0]

        def closure():
            opt.zero_grad()
            T = terms()
            tot = total(T)
            tot.backward()
            calls[0] += 1
            if calls[0] % args.log_every == 0 or calls[0] == 1:
                log("lbfgs", calls[0], tot, T)
            return tot

        try:
            opt.step(closure)
        except KeyboardInterrupt:
            print("  L-BFGS stopped by user")

    T = terms()
    log("final", 0, total(T), T)
    final_terms = {k: v.item() for k, v in T.items()}
    train_time = time.time() - tic

    from scipy.stats import qmc
    fresh = []
    for k, r in enumerate([r for r in runs if r["split"] == "train"]):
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

    learned = dict(D=model.D().item())
    if args.model == "langmuir":
        import torch.nn.functional as F
        learned.update(H=F.softplus(model.rawH).item(), b=F.softplus(model.rawb).item())
    if args.model in ("langmuir", "monotone", "m3"):
        with torch.no_grad():
            cc = torch.linspace(0.0, C_REF, 121, dtype=dtype).view(-1, 1)
            learned["isotherm_c"] = cc.view(-1).tolist()
            learned["isotherm_q"] = model.isotherm(cc).view(-1).tolist()
    return model, predict, history, train_time, res_fresh, final_terms, learned


# ----------------------------------------------------------------------------- figures
def make_figures(outdir, runs, curves, metrics, iso, history, tag, enant):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = next(r for r in runs if r["split"] == "test")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    n = test["name"]
    ax.plot(curves[f"{n}_t"], curves[f"{n}_c_out_meas"], "k", lw=2, label="measured")
    ax.plot(curves[f"{n}_t"], curves[f"{n}_c_out_pred"], "--", color="tab:blue", lw=1.8, label=f"{tag} PINN")
    ax.set_title(f"Held-out run {n} (rel. L2 {metrics[n]['relL2_outlet_vs_measured']:.3f})", fontsize=9)
    ax.set_xlabel("time (min)"); ax.set_ylabel("outlet concentration (g/L)"); ax.legend(fontsize=8)
    ax = axes[1]
    for r in runs:
        if r["split"] == "test":
            continue
        line, = ax.plot(curves[f"{r['name']}_t"], curves[f"{r['name']}_c_out_meas"], lw=2, alpha=0.5)
        ax.plot(curves[f"{r['name']}_t"], curves[f"{r['name']}_c_out_pred"], "--", color=line.get_color(),
                lw=1.5, label=r["name"])
    ax.set_title("Training runs: measured (solid) vs PINN (dashed)", fontsize=9)
    ax.set_xlabel("time (min)"); ax.legend(fontsize=8)
    lo = min(r["t"][np.argmax(r["c_out"])] for r in runs) - 3
    for ax in axes:
        ax.set_xlim(max(lo, 0), runs[0]["t"][-1])
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "elution.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(curves["iso_cloud_c"], curves["iso_cloud_q"], ".", ms=1.5, color="tab:blue", alpha=0.4,
            label=f"{tag}: predicted q* in the column")
    ax.plot(curves["iso_meas_c"], curves["iso_meas_q"], "s", color="tab:red", ms=5, label="measured isotherm")
    ax.set_xlabel("fluid concentration c (g/L)"); ax.set_ylabel("solid concentration q* (g/L)")
    ax.set_title(f"Enantiomer {enant}: rel. L2 vs measured {iso['relL2_isotherm_vs_measured']:.3f}, "
                 f"spread {iso['isotherm_spread']:.3f}", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "isotherm.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for key in ["total", "ic", "inlet", "outlet", "pde"]:
        ys = [h[key] for h in history]
        if max(ys) > 0:
            ax.semilogy(ys, label=key)
    ax.set_xlabel("log entry (Adam, then L-BFGS)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "loss.png"), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enant", type=int, choices=[1, 2], default=2, help="1: OE1-OE4 (test OE3); 2: OE5-OE8 (test OE7)")
    ap.add_argument("--model", choices=list(TAGS), default="free")
    ap.add_argument("--fit-D", action="store_true", help="learn the apparent dispersion D as well")
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--out", default="5_real_data_study/results")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=50, help="paper: 5 x 50 for the experimental case")
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--iso-width", type=int, default=32)
    ap.add_argument("--iso-depth", type=int, default=2)
    ap.add_argument("--quad", type=int, default=8, help="Gauss-Legendre points of the monotone isotherm")
    ap.add_argument("--henry-init", choices=["retention", "none"], default="retention")
    ap.add_argument("--n-colloc", type=int, default=5000)
    ap.add_argument("--n-ic", type=int, default=101)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the outlet term (paper: 1)")
    ap.add_argument("--pde-weight", type=float, default=None, help="default 1, and 0 for --model data")
    ap.add_argument("--adam", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lbfgs", type=int, default=6000)
    ap.add_argument("--double", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="smoke test: 1000 points, 100 Adam + 100 L-BFGS")
    a = ap.parse_args()
    if a.pde_weight is None:
        a.pde_weight = 0.0 if a.model == "data" else 1.0
    if a.quick:
        a.n_colloc, a.adam, a.lbfgs, a.log_every = 1000, 100, 100, 20
    if a.tag is None:
        a.tag = TAGS[a.model] + ("D" if a.fit_D else "")
    tag = a.tag + ("-quick" if a.quick else "")
    outdir = os.path.join(a.out, f"{tag}_e{a.enant}_seed{a.seed}")
    os.makedirs(outdir, exist_ok=True)

    runs, P, meas_iso = load_real(a.data, a.enant)
    H0 = henry_from_retention(runs, P)
    coef = coefficients(P)
    print(f"{tag}: enantiomer {a.enant}, model {a.model}, fit D {a.fit_D}, seed {a.seed}")
    print(f"  L {P['L']} cm, u {P['u']:.4f} cm/min, eps {P['eps']}, T {P['T']} min, D0 {P['D']} cm2/min")
    print(f"  nu1 {coef['nu1']:.3f}, nu2 {coef['nu2']:.4e}, nu3 {coef['nu3']:.4f}; Henry init {H0:.3f}")
    for r in runs:
        print(f"  {r['name']} ({r['split']:5s}) c0 {r['c0']:.3f} g/L  tau {r['tau']:.2f} min  zeta {r['zeta']:.3f}")

    model, predict, history, train_time, res_fresh, final_terms, learned = train(a, runs, P, H0)
    metrics, iso, curves = evaluate(predict, runs, P, meas_iso)
    summary = dict(config=vars(a), coefficients=coef, henry_init=H0, train_time_s=train_time,
                   mean_abs_pde_residual_fresh=res_fresh, final_loss_terms=final_terms,
                   dispersion=plates(P, learned["D"]), learned=learned, isotherm=iso, runs=metrics)
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(outdir, "history.json"), "w") as f:
        json.dump(history, f)
    np.savez_compressed(os.path.join(outdir, "curves.npz"), **curves)
    import torch
    torch.save(model.state_dict(), os.path.join(outdir, "model.pt"))
    make_figures(outdir, runs, curves, metrics, iso, history, a.tag, a.enant)

    print(f"\nTraining time {train_time:.0f} s, mean |PDE residual| on fresh points {res_fresh:.3e}")
    print(f"D = {learned['D']:.4f} cm2/min -> plates N = {summary['dispersion']['plates_N']:.0f}"
          + (f"; Langmuir H = {learned['H']:.3f}, b = {learned['b']:.4f}" if "H" in learned else ""))
    print(f"{'run':5s} {'split':5s} {'outlet vs measured':>19s} {'peak pred/meas':>16s} {'mass':>6s}")
    for n, m in metrics.items():
        print(f"{n:5s} {m['split']:5s} {m['relL2_outlet_vs_measured']:19.4f} "
              f"{m['peak_pred']:7.3f}/{m['peak_measured']:<7.3f} {m['mass_out_over_in_pred']:6.3f}")
    print(f"isotherm vs measured: rel. L2 {iso['relL2_isotherm_vs_measured']:.3f}, within 10% "
          f"{iso['within_10pct']:.2f}, spread {iso['isotherm_spread']:.3f}")
    print(f"Paper (Subraveti et al. 2023): test error 0.03 (OE3), 0.08 (OE7). Results in {outdir}")


if __name__ == "__main__":
    main()
