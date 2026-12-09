"""Export held-out measured curves and model predictions (seed 1234) for the native deck charts."""
import csv, numpy as np
from pathlib import Path
R = Path("results"); V = R / "variants"
for case, test, files in [("oe7", "OE7", [("PANACHE (free q*)", R / "oe7_seed1234.npz"), ("Data-only network", V / "oe7_data_seed1234.npz"),
                                          ("Langmuir PINN + fitted D", V / "oe7_langmuir_fitD_seed1234.npz"),
                                          ("Monotone-isotherm PINN + fitted D", V / "oe7_mono_fitD_seed1234.npz")]),
                          ("oe3", "OE3", [("PANACHE (free q*)", V / "oe3_free_seed1234.npz"), ("Data-only network", V / "oe3_data_seed1234.npz"),
                                          ("Langmuir PINN + fitted D", V / "oe3_langmuir_fitD_seed1234.npz"),
                                          ("Monotone-isotherm PINN + fitted D", V / "oe3_mono_fitD_seed1234.npz")])]:
    d = [np.load(f) for _, f in files]
    t, m = d[0][test + "_t"], d[0][test + "_data"]
    with open(R / f"deck_curves_{case}.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["t_min", f"{test} measured (digitised)"] + [n for n, _ in files])
        for i in range(len(t)):
            w.writerow([f"{t[i]:.3f}", f"{m[i]:.4f}"] + [f"{x[test + '_pred_c'][i]:.4f}" for x in d])
    print(case, len(t), "rows")
