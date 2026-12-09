"""
build_real_data.py
==================
Builds the real (experimental) data set of the project in data/real/ from two sources:

1. Enantiomer 2 (more-retained Troeger's base enantiomer), runs OE5-OE8: the experimental
   elution curves of Mihlbachler et al. (2002) as digitised by the paper's authors and released
   with their code (ChromPANACHE, GPL-3.0,
   https://github.com/ArvindRajendran/ChromPANACHE, file train_data.mat, commit caf2448).
   A verbatim copy is kept in data/real/source/.
2. Enantiomer 1 (less-retained enantiomer), runs OE1-OE4, and the experimentally measured
   isotherms of both enantiomers: digitised from Subraveti et al. (2023), Figs. 7(a), 8(a) and 10,
   by 5_real_data_study/digitise/digitise_paper.py (JSON in 5_real_data_study/digitise/out/).

The measurements are those of Mihlbachler et al., J. Chromatogr. A 955 (2002) 35-52:
overload elution of the pure enantiomers of Troeger's base on Chiralpak AD (10 cm x 1 cm ID),
pure 2-propanol, 1 mL/min, total porosity 0.648.

Processing of the digitised enantiomer-1 curves
-----------------------------------------------
* The figures show 7.5-12.5 min. Before 7.5 min the outlet is set to zero, with a linear ramp
  from 7.0 to 7.5 min up to the first digitised value (about 0.05 g/L, the detector baseline).
* OE3, the held-out run, is taken from Fig. 8(a), where it is drawn alone; OE1, OE2 and OE4
  come from Fig. 7(a). The four curves are made pointwise ordered (OE1 <= OE2 <= OE3 <= OE4),
  as they must be for the same feed and longer injections, and smoothed with a 5-point median
  filter to remove single-pixel glitches where lines cross.
* They are resampled on 0-12.5 min every 0.025 min (501 points; the paper used 500).
* The inlet is a rectangular pulse of 5.52 g/L for 0 < t <= tau (tau = 0.5, 1, 1.5, 2 min),
  in the same format as the authors' released enantiomer-2 inlet signals.

Usage (from the repository root)
-----
  python 5_real_data_study/build_real_data.py
  python 5_real_data_study/build_real_data.py --mat path/to/train_data.mat --digitised 5_real_data_study/digitise/out
"""
import argparse
import json
import os

import numpy as np

COLUMN = dict(
    L_cm=10.0, inner_diameter_cm=1.0, flow_mL_per_min=1.0, total_porosity=0.648,
    # interstitial velocity = Q / (pi r^2 eps); the released code uses 1.964875841 cm/min
    u_cm_per_min=1.964875841,
    # apparent dispersion: the released code gives 0.1071 cm^2/min for enantiomer 2; the paper says
    # it was "adjusted to match the elution curves" for each enantiomer but does not print the
    # enantiomer-1 value, so the same value is used as a starting point there
    D_app_published_cm2_per_min=0.1071,
    stationary_phase="Chiralpak AD (amylose tris(3,5-dimethylphenylcarbamate) on silica)",
    mobile_phase="2-propanol",
    solute="Troeger's base, pure enantiomers",
)
RUNS = {
    1: dict(names=["OE1", "OE2", "OE3", "OE4"], c0=[5.52] * 4, tau=[0.5, 1.0, 1.5, 2.0],
            train=["OE1", "OE2", "OE4"], test="OE3", T=12.5, dt=0.025),
    2: dict(names=["OE5", "OE6", "OE7", "OE8"], c0=[1.30825, 2.6165, 3.92475, 5.233], tau=[2.0] * 4,
            train=["OE5", "OE6", "OE8"], test="OE7", T=21.0, dt=0.04),
}


def inlet(t, c0, tau):
    return np.where((t > 0) & (t <= tau + 1e-9), c0, 0.0)


def enantiomer2(mat_path):
    import scipy.io as sio
    d = sio.loadmat(mat_path)
    t = d["t"].ravel().astype(float)
    cin, cout = d["csolin"][0, 0], d["csolout"][0, 0]
    out = {"t_min": t}
    for j, name in enumerate(RUNS[2]["names"], start=1):
        out[f"cin_{name}"] = np.asarray(cin[f"exp{j}"], float).ravel()
        out[f"cout_{name}"] = np.asarray(cout[f"exp{j}"], float).ravel()
    return out


def enantiomer1(dig_dir):
    from scipy.signal import medfilt
    R = RUNS[1]
    t = np.round(np.arange(0.0, R["T"] + 1e-9, R["dt"]), 6)
    f7 = json.load(open(os.path.join(dig_dir, "fig7a.json")))
    f8 = json.load(open(os.path.join(dig_dir, "fig8a.json")))
    raw = {}
    for name in R["names"]:
        src = f8 if name == "OE3" else f7
        ts, cs = np.array(src["t_min"]), np.array(src[name])
        c = np.interp(t, ts, cs, left=np.nan, right=np.nan)
        t_first = ts.min()
        c_first = cs[np.argmin(ts)]
        ramp = (t >= t_first - 0.5) & (t < t_first)
        c[t < t_first - 0.5] = 0.0
        c[ramp] = c_first * (t[ramp] - (t_first - 0.5)) / 0.5
        c[t > ts.max()] = cs[np.argmax(ts)]      # (only the last grid point, 12.5 min)
        raw[name] = c
    # pointwise order OE1 <= OE2 <= OE3 <= OE4, anchored on OE3 (the cleanest curve)
    raw["OE4"] = np.maximum(raw["OE4"], raw["OE3"])
    raw["OE2"] = np.minimum(raw["OE2"], raw["OE3"])
    raw["OE1"] = np.minimum(raw["OE1"], raw["OE2"])
    out = {"t_min": t}
    for name, c0, tau in zip(R["names"], R["c0"], R["tau"]):
        out[f"cin_{name}"] = inlet(t, c0, tau)
        out[f"cout_{name}"] = np.maximum(medfilt(raw[name], 5), 0.0)
    return out


def write_csv(path, cols, header_note):
    keys = list(cols)
    arr = np.column_stack([cols[k] for k in keys])
    with open(path, "w", newline="") as f:
        for line in header_note.strip().splitlines():
            f.write("# " + line + "\n")
        f.write(",".join(keys) + "\n")
        for row in arr:
            f.write(",".join(f"{v:.6g}" for v in row) + "\n")


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", default="data/real/source/ChromPANACHE_train_data.mat")
    ap.add_argument("--digitised", default="5_real_data_study/digitise/out")
    ap.add_argument("--out", default="data/real")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    e2 = enantiomer2(a.mat)
    write_csv(os.path.join(a.out, "enantiomer2_OE5-OE8_measured.csv"), e2, """
Troeger's base, enantiomer 2 (more retained), overload elution runs OE5-OE8 (Mihlbachler et al. 2002).
Experimental elution curves digitised by Subraveti et al. and released with ChromPANACHE (GPL-3.0), file train_data.mat.
Units: time in min, concentrations in g/L. cin = inlet (rectangular 2-min pulse), cout = measured outlet.
Training runs OE5, OE6, OE8; held-out test run OE7 (as in the paper).""")

    e1 = enantiomer1(a.digitised)
    write_csv(os.path.join(a.out, "enantiomer1_OE1-OE4_digitised.csv"), e1, """
Troeger's base, enantiomer 1 (less retained), overload elution runs OE1-OE4 (Mihlbachler et al. 2002).
Outlet curves DIGITISED from Subraveti et al. 2023, Fig. 7(a) (OE1, OE2, OE4) and Fig. 8(a) (OE3);
zero before 7.0 min (ramp 7.0-7.5 min to the detector baseline), see 5_real_data_study/build_real_data.py.
Units: time in min, concentrations in g/L. cin = inlet (rectangular pulse 5.52 g/L, 0.5/1/1.5/2 min).
Training runs OE1, OE2, OE4; held-out test run OE3 (as in the paper).""")

    rows = []
    for enant, fig in ((1, "fig10a"), (2, "fig10b")):
        for c, q in json.load(open(os.path.join(a.digitised, fig + ".json"))):
            rows.append((enant, c, q))
    rows = np.array(rows)
    write_csv(os.path.join(a.out, "isotherms_measured_digitised.csv"),
              {"enantiomer": rows[:, 0], "c_gL": rows[:, 1], "q_gL": rows[:, 2]}, """
Experimentally measured single-component adsorption isotherms of Troeger's base enantiomers on
Chiralpak AD in 2-propanol (Mihlbachler et al. 2002), DIGITISED from Subraveti et al. 2023, Fig. 10
(red squares). c = fluid-phase, q = solid-phase concentration, both g/L (q per volume of solid,
consistent with F = (1 - eps)/eps, eps = 0.648, in the ED model).""")

    meta = dict(column=COLUMN, runs={k: {kk: vv for kk, vv in v.items()} for k, v in RUNS.items()},
                sources=dict(
                    measurements="Mihlbachler, Kaczmarski, Seidel-Morgenstern, Guiochon, J. Chromatogr. A 955 (2002) 35-52",
                    paper="Subraveti, Li, Prasad, Rajendran, Ind. Eng. Chem. Res. 62 (2023) 5929-5944",
                    released_data="https://github.com/ArvindRajendran/ChromPANACHE (train_data.mat, GPL-3.0, commit caf2448)"))
    with open(os.path.join(a.out, "real_data.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("written to", a.out)
    for e, d in ((1, e1), (2, e2)):
        for name in RUNS[e]["names"]:
            t, ci, co = d["t_min"], d[f"cin_{name}"], d[f"cout_{name}"]
            print(f"  {name}: peak {co.max():.3f} g/L at {t[np.argmax(co)]:.2f} min, "
                  f"outlet/inlet mass {trapz(co, t) / trapz(ci, t):.3f}")
    print(f"  isotherm points: {int((rows[:, 0] == 1).sum())} (enantiomer 1), {int((rows[:, 0] == 2).sum())} (enantiomer 2)")


if __name__ == "__main__":
    main()
