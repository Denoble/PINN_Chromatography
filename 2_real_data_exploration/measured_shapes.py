"""Shape of EVERY measured elution curve in the workbook (digitised from Mihlbachler et al. 2002).
Measured data are the ground truth: no smoothing, no fitting, no baseline correction."""
import csv
import numpy as np, openpyxl
import matplotlib.pyplot as plt
import make_figures as mf
import train_panache_torch as tp

# label, sheet, header row, time col, outlet col
TR, TE = "Training data - experiment", "Test data - experiment"
GROUPS = [
    ("Enantiomer 1, pure", [("OE1", TR, 0, 2), ("OE2", TR, 0, 4), ("OE3", TE, 0, 2), ("OE4", TR, 0, 6)]),
    ("Enantiomer 2, pure", [("OE5", TR, 8, 10), ("OE6", TR, 8, 12), ("OE7", TE, 4, 6), ("OE8", TR, 8, 14)]),
    ("Racemic: enantiomer 1", [("OE9", TR, 16, 18), ("OE10", TR, 16, 22), ("OE11", TE, 8, 10), ("OE12", TR, 16, 26)]),
    ("Racemic: enantiomer 2", [("OE9", TR, 16, 20), ("OE10", TR, 16, 24), ("OE11", TE, 8, 12), ("OE12", TR, 16, 28)]),
]
wb = openpyxl.load_workbook(tp.XLSX, read_only=True, data_only=True)
sheets = {n: list(wb[n].iter_rows(values_only=True)) for n in (TR, TE)}


def series(sheet, tc, cc):
    a = [(r[tc], r[cc]) for r in sheets[sheet] if len(r) > cc and isinstance(r[tc], (int, float)) and isinstance(r[cc], (int, float))]
    return np.array(a, float).T


def widths(t, c, frac):
    """front and back half-widths at frac of peak height (first crossing either side of the maximum)."""
    i = int(c.argmax()); h = frac * c[i]
    left = np.where(c[:i] < h)[0]; right = np.where(c[i:] < h)[0]
    if not len(left) or not len(right):
        return np.nan, np.nan
    return t[i] - t[left[-1]], t[i + right[0]] - t[i]


rows = [("group", "run", "t_peak_min", "peak_g_per_L", "front_10pct_min", "back_10pct_min", "As_10pct",
         "front_2pct_min", "back_2pct_min", "last_value_over_peak")]
colors = (mf.BLUE, mf.ORANGE, mf.AQUA, mf.VIOLET)
fig, ax = plt.subplots(2, 2, figsize=(13.3, 6.4))
for a, (group, runs) in zip(ax.ravel(), GROUPS):
    for (name, sh, tc, cc), col in zip(runs, colors):
        t, c = series(sh, tc, cc)
        a.plot(t, c, color=col, label=name)
        f, b = widths(t, c, 0.10); f2, b2 = widths(t, c, 0.02)
        rows.append((group, name, f"{t[c.argmax()]:.3f}", f"{c.max():.3f}", f"{f:.2f}", f"{b:.2f}", f"{b/f:.2f}",
                     f"{f2:.2f}", f"{b2:.2f}", f"{c[-1]/c.max():.4f}"))
    a.set_title(group, fontsize=12); a.legend(fontsize=9); a.set_xlabel("time (min)"); a.set_ylabel("outlet (g/L)")
    on = [series(s, tc, cc) for _, s, tc, cc in runs]
    a.set_xlim(min(t[c > 0.02 * c.max()][0] for t, c in on) - 0.7, max(t[c > 0.02 * c.max()][-1] for t, c in on) + 1.0)
mf.save(fig, "00_measured_all.png")
with open(mf.RES / "measured_shapes.csv", "w") as fh:
    csv.writer(fh).writerows(rows)
for r in rows: print(r)

print("--- OE7: model versus measurement")
r = np.load(mf.RES / "oe7_seed1234.npz")
for lab, c in [("measured", r["OE7_data"]), ("PINN", r["OE7_pred_c"])]:
    t = r["OE7_t"]; f, b = widths(t, c, 0.1)
    print(lab, "front %.2f back %.2f As %.2f min value %.4f max rise %.3f max fall %.3f" %
          (f, b, b / f, c.min(), np.diff(c).max() / (t[1] - t[0]), -np.diff(c).min() / (t[1] - t[0])))
