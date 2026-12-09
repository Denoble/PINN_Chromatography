"""PINN against MEASURED curves only (Tröger's base, enantiomer 2, digitised)."""
import csv
import numpy as np
import matplotlib.pyplot as plt
import make_figures as mf

r = np.load(mf.RES / "oe7_seed1234.npz")
fig = plt.figure(figsize=(13.3, 5.2))
gs = fig.add_gridspec(2, 3, width_ratios=[1.5, 1, 1], height_ratios=[1, 1])
main, res = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
small = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 1])]
rows = [("run", "role", "rel_L2", "peak_measured", "peak_pinn", "t_peak_measured", "t_peak_pinn")]
for a, run in zip([main] + small, ["OE7", "OE5", "OE6", "OE8"]):
    t, d, p = r[run + "_t"], r[run + "_data"], r[run + "_pred_c"]
    a.plot(t, d, color=mf.INK, ls="--", label="Measured"); a.plot(t, p, color=mf.BLUE, label="PINN")
    role = "held out" if run == "OE7" else "used in training"
    a.set_title(f"{run}: {role}", fontsize=12); a.set_xlim(11, 21)
    rows.append((run, role, f"{mf.l2(p, d):.3f}", f"{d.max():.2f}", f"{p.max():.2f}", f"{t[d.argmax()]:.2f}", f"{t[p.argmax()]:.2f}"))
main.legend(fontsize=10); main.set_ylabel("outlet (g/L)")
t, e = r["OE7_t"], r["OE7_pred_c"] - r["OE7_data"]
res.plot(t, e, color=mf.ORANGE); res.axhline(0, color=mf.INK, lw=0.8); res.set_xlim(11, 21)
res.set_title("OE7: PINN minus measured", fontsize=12); res.set_ylabel("g/L"); res.set_xlabel("time (min)")
for a in small:
    a.set_xlabel("time (min)")
mf.save(fig, "07_pinn_vs_measured.png")
with open(mf.RES / "pinn_vs_measured.csv", "w") as f:
    csv.writer(f).writerows(rows)
for x in rows: print(x)
print("largest OE7 error g/L", round(float(np.abs(e).max()), 3), "at min", float(t[np.abs(e).argmax()]))
