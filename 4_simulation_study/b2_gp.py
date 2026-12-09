"""
b2_gp.py
========
B2: Gaussian-process regression baseline (no physics), as in the proposal:
"predicts c_out(t) from (t, c0, tau), squared-exponential kernel".

For each component, the GP is trained on the outlet curves of the three training
runs, with inputs (t/t0, zeta), and predicts the outlet curve of the test run.
zeta is the injection parameter varied in the case, exactly as in M1:
    component 1: zeta = tau / 100 s       component 2: zeta = c0 / 3.5 mg/mL
Targets are scaled by c0 per run (as in M1).

Kernel: constant * RBF(anisotropic, separate length scales for t and zeta)
        + white noise; hyperparameters fitted by maximum marginal likelihood.

A GP predicts only the outlet curve: there is no space-time field and no
isotherm, so those metrics are not reported.

Usage (from the repository root)
-----
  python 4_simulation_study/b2_gp.py --comp 1
  python 4_simulation_study/b2_gp.py --comp 2 --train-data dg
"""

import argparse
import json
import os
import time

import numpy as np

from panache_pinn import RUNS, load_run, rel_l2, trapz


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp", type=int, choices=[1, 2], default=1)
    ap.add_argument("--data", default="data/dg")
    ap.add_argument("--train-data", choices=["workbook", "dg"], default="workbook")
    ap.add_argument("--stride", type=int, default=2,
                    help="use every n-th time point for training (GP cost grows as n^3)")
    ap.add_argument("--restarts", type=int, default=5, help="optimizer restarts for the kernel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="4_simulation_study/results")
    a = ap.parse_args()

    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

    train_names, test_name = RUNS[a.comp]
    runs = [load_run(a.data, n, a.comp) for n in train_names + [test_name]]
    T = runs[0]["P"]["T"]
    key = "c_out_workbook" if a.train_data == "workbook" else "c_out_dg"

    X, y = [], []
    for r in runs[:3]:
        tb = r["t"][::a.stride] / T
        X.append(np.column_stack([tb, np.full_like(tb, r["zeta"])]))
        y.append(r[key][::a.stride] / r["c0"])
    X, y = np.vstack(X), np.concatenate(y)

    kernel = (ConstantKernel(0.3, (1e-3, 1e2))
              * RBF(length_scale=[0.02, 0.3], length_scale_bounds=[(1e-3, 1.0), (1e-2, 1e2)])
              + WhiteKernel(1e-4, (1e-8, 1e-1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=a.restarts, random_state=a.seed)
    print(f"B2 (GP): component {a.comp}, {len(y)} training points, trained on {a.train_data} curves")
    tic = time.time()
    gp.fit(X, y)
    fit_time = time.time() - tic
    print(f"  fitted in {fit_time:.1f} s, kernel: {gp.kernel_}")

    metrics, preds = {}, {}
    for r in runs:
        tb = r["t"] / T
        mean, std = gp.predict(np.column_stack([tb, np.full_like(tb, r["zeta"])]), return_std=True)
        c_out, c_std = mean * r["c0"], std * r["c0"]
        preds[r["name"]] = dict(c_out=c_out, c_std=c_std)
        metrics[r["name"]] = dict(
            split="test" if r["name"] == test_name else "train",
            c0=r["c0"], tau=r["tau"],
            relL2_outlet_vs_workbook=rel_l2(c_out, r["c_out_workbook"]),
            relL2_outlet_vs_dg=rel_l2(c_out, r["c_out_dg"]),
            peak_pred=float(c_out.max()), peak_dg=float(r["c_out_dg"].max()),
            peak_workbook=float(r["c_out_workbook"].max()),
            min_pred=float(c_out.min()),
            mass_out_over_in=trapz(c_out, r["t"]) / trapz(r["c_in"], r["t"]),
        )

    outdir = os.path.join(a.out, f"B2_comp{a.comp}_{a.train_data}_seed{a.seed}")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(dict(config=vars(a), kernel=str(gp.kernel_), fit_time_s=fit_time,
                       runs=metrics), f, indent=2)
    np.savez_compressed(os.path.join(outdir, "predictions.npz"),
                        **{f"{n}_{k}": v for n, d in preds.items() for k, v in d.items()})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    r = runs[3]
    ax = axes[0]
    ax.plot(r["t"], r["c_out_workbook"], color="tab:red", lw=2, label="Workbook (paper ED model)")
    ax.plot(r["t"], r["c_out_dg"], color="k", lw=1, label="DG (converged)")
    ax.plot(r["t"], preds[test_name]["c_out"], "--", color="tab:green", lw=1.8, label="B2 GP mean")
    ax.fill_between(r["t"], preds[test_name]["c_out"] - 2 * preds[test_name]["c_std"],
                    preds[test_name]["c_out"] + 2 * preds[test_name]["c_std"],
                    color="tab:green", alpha=0.2, label="GP +/- 2 std")
    ax.set_title(f"Test run {test_name}  (rel. L2 vs workbook "
                 f"{metrics[test_name]['relL2_outlet_vs_workbook']:.3f})", fontsize=9)
    ax.set_xlabel("time (s)"); ax.set_ylabel("outlet concentration (mg/mL)"); ax.legend(fontsize=8)
    ax = axes[1]
    for x in runs[:3]:
        line, = ax.plot(x["t"], x[key], lw=2, alpha=0.5)
        ax.plot(x["t"], preds[x["name"]]["c_out"], "--", color=line.get_color(), lw=1.5)
    ax.set_title("Training runs: data (solid) vs GP (dashed)", fontsize=9)
    ax.set_xlabel("time (s)")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "elution.png"), dpi=150); plt.close(fig)

    print(f"\n{'run':14s} {'split':5s} {'outlet/wb':>10s} {'outlet/DG':>10s} {'peak':>7s} {'min':>7s} {'mass':>6s}")
    for n, m in metrics.items():
        print(f"{n:14s} {m['split']:5s} {m['relL2_outlet_vs_workbook']:10.4f} {m['relL2_outlet_vs_dg']:10.4f} "
              f"{m['peak_pred']:7.3f} {m['min_pred']:7.3f} {m['mass_out_over_in']:6.3f}")
    print(f"Results saved in {outdir}")


if __name__ == "__main__":
    main()
