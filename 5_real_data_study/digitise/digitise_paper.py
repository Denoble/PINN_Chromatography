"""
digitise_paper.py
=================
Digitises, from the figures of Subraveti et al., Ind. Eng. Chem. Res. 62 (2023) 5929-5944:

  Fig. 7(a)  measured elution curves OE1, OE2, OE4 (enantiomer 1, the less-retained one)
  Fig. 8(a)  measured elution curve OE3 (enantiomer 1, the paper's held-out test run)
  Fig. 9(a)  measured elution curve OE7 (enantiomer 2), used only to VALIDATE the method
             against the authors' released measurement of the same run
  Fig. 10    experimentally measured adsorption isotherms of both enantiomers (red squares)

The measurements themselves are those of Mihlbachler et al., J. Chromatogr. A 955 (2002) 35-52.
The paper's figures are 300-dpi images inside the PDF. The PDF is copyrighted (ACS) and is not
part of this repository: obtain it through a library, then

    pdfimages -png -f 10 -l 13 paper.pdf fig        (poppler-utils; gives fig-000.png ... fig-003.png)
    python 5_real_data_study/digitise/digitise_paper.py --images fig-000.png fig-001.png fig-002.png fig-003.png

fig-000 = Fig. 7, fig-001 = Fig. 8, fig-002 = Fig. 9, fig-003 = Fig. 10.
The outputs (JSON, in 5_real_data_study/digitise/out/) are turned into data/real/*.csv by
5_real_data_study/build_real_data.py. The CSV files are committed, so this step is needed only to check or
redo the digitisation.

Method
------
* Axes: each panel's frame is found from long black lines, the tick marks from short black
  segments next to it, and pixel -> value maps are fitted to the known tick labels.
* Curves (red, solid): at each pixel column the red line pieces are found. Every red pixel belongs
  to some curve and the curves are ordered (a longer injection never gives a lower outlet curve),
  so the k curves are mapped onto the pieces by an order-preserving map that uses every piece
  (overlapping lines share one); of all such maps the one closest to the previous column is used.
* Isotherm points (red filled squares): connected red components; blobs of two or three
  touching squares are split with k-means, k = blob area / single-square area.

Validation: the digitised OE7 curve of Fig. 9(a) differs from the authors' released measurement
(ChromPANACHE train_data.mat) by 0.6 % (relative L2) and at most 0.05 g/L.
"""
import argparse
import itertools
import json
import os

import numpy as np
from PIL import Image


# ---------------------------------------------------------------- image helpers
def load(p):
    return np.asarray(Image.open(p).convert("RGB")).astype(int)


def black(a):
    return (a[..., 0] < 90) & (a[..., 1] < 90) & (a[..., 2] < 90)


def red(a):
    return (a[..., 0] > 150) & (a[..., 1] < 90) & (a[..., 2] < 90)


def frame(a, box):
    """Pixel columns/rows (L, R, T, B) of the plot frame inside box = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    b = black(a[y0:y1, x0:x1])
    cols = np.where(b.sum(0) > 0.6 * (y1 - y0))[0]
    rows = np.where(b.sum(1) > 0.6 * (x1 - x0))[0]
    return x0 + cols.min(), x0 + cols.max(), y0 + rows.min(), y0 + rows.max()


def _groups(v):
    out, cur = [], []
    for x in v:
        if cur and x - cur[-1] > 2:
            out.append(float(np.mean(cur)))
            cur = []
        cur.append(x)
    if cur:
        out.append(float(np.mean(cur)))
    return out


def ticks(a, fr):
    """Tick positions on the bottom (x) and left (y) axes, inside or outside the frame."""
    L, R, T, B = fr
    b = black(a)
    bx = [x for x in range(L + 4, R - 3) if b[B + 3:B + 11, x].sum() >= 5 or b[B - 11:B - 3, x].sum() >= 6]
    ly = [y for y in range(T + 4, B - 3) if b[y, L - 11:L - 3].sum() >= 5 or b[y, L + 3:L + 11].sum() >= 6]
    return _groups(bx), _groups(ly)


def axis_maps(a, box, xt, yt, drop_x=()):
    fr = frame(a, box)
    bx, ly = ticks(a, fr)
    bx = [v for i, v in enumerate(bx) if i not in drop_x]
    if len(bx) != len(xt) or len(ly) != len(yt):
        raise RuntimeError(f"tick detection failed: x {bx}, y {ly}")
    px, py = np.polyfit(bx, xt, 1), np.polyfit(ly, yt, 1)
    return fr, (lambda v: np.polyval(px, v)), (lambda v: np.polyval(py, v))


# ---------------------------------------------------------------- curves
def _runs(m, x, T, B):
    ys = np.where(m[T:B + 1, x])[0] + T
    if ys.size == 0:
        return []
    out, cur = [], [ys[0]]
    for y in ys[1:]:
        if y - cur[-1] > 2:
            out.append(float(np.mean(cur)))
            cur = []
        cur.append(y)
    out.append(float(np.mean(cur)))
    return out


def _maps(k, n):
    """Non-decreasing surjective maps {0..k-1} -> {0..n-1}."""
    for cuts in itertools.combinations(range(1, k), n - 1):
        b = (0,) + cuts + (k,)
        yield [j for j in range(n) for _ in range(b[j + 1] - b[j])]


def curves(img, box, xt, yt, labels, legend=None, drop_x=()):
    """Digitise k ordered solid red curves; labels ordered from the highest curve to the lowest."""
    a = load(img)
    k = len(labels)
    (L, R, T, B), fx, fy = axis_maps(a, box, xt, yt, drop_x)
    m = red(a)
    m[:, :L + 2] = 0
    m[:, R - 1:] = 0
    m[:T + 2] = 0
    m[B - 1:] = 0
    if legend:
        x0, y0, x1, y1 = legend
        m[y0:y1, x0:x1] = 0
    cols = list(range(L + 4, R - 3))
    cands = [x for x in cols if len(_runs(m, x, T, B)) == k]
    start = cands[len(cands) // 2]
    Y = {start: sorted(_runs(m, start, T, B))}
    for step in (+1, -1):
        prev, x = Y[start], start + step
        while L + 4 <= x < R - 3:
            rs = sorted(_runs(m, x, T, B))
            if len(rs) > k:  # stray red: keep the k pieces nearest the previous column
                rs = sorted(sorted(rs, key=lambda r: min(abs(r - p) for p in prev))[:k])
            if not rs:
                Y[x] = [None] * k
            else:
                best = min(_maps(k, len(rs)), key=lambda mp: sum(abs(rs[mp[c]] - prev[c]) for c in range(k)))
                Y[x] = [rs[best[c]] for c in range(k)]
                prev = Y[x]
            x += step
    xs = np.array(sorted(Y))
    out = {"t_min": [float(v) for v in fx(xs)]}
    for c, lab in enumerate(labels):
        yv = np.array([np.nan if Y[x][c] is None else Y[x][c] for x in xs], float)
        ok = ~np.isnan(yv)
        out[lab] = [float(max(fy(p), 0.0)) for p in np.interp(xs, xs[ok], yv[ok])]
    return out


# ---------------------------------------------------------------- isotherm points
def squares(img, box, xt, yt, legend):
    from scipy import ndimage
    from sklearn.cluster import KMeans
    a = load(img)
    (L, R, T, B), fx, fy = axis_maps(a, box, xt, yt)
    m = red(a)
    m[:, :L] = 0
    m[:, R + 1:] = 0
    m[:T] = 0
    m[B + 1:] = 0
    x0, y0, x1, y1 = legend
    m[y0:y1, x0:x1] = 0
    lab, n = ndimage.label(m)
    areas = np.array(ndimage.sum(m, lab, range(1, n + 1)))
    single = np.median(areas[areas > 20])
    pts = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        if areas[i] < 0.3 * single:
            continue
        ys, xs = np.where(lab[sl] == i + 1)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        k = int(round(areas[i] / single))
        if k <= 1:
            pts.append((xs.mean(), ys.mean()))
        else:
            km = KMeans(k, n_init=10, random_state=0).fit(np.column_stack([xs, ys]))
            pts += [tuple(cc) for cc in km.cluster_centers_]
    return sorted((float(fx(px)), float(fy(py))) for px, py in pts)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs=4, required=True, metavar=("FIG7", "FIG8", "FIG9", "FIG10"))
    ap.add_argument("--out", default="5_real_data_study/digitise/out")
    a = ap.parse_args()
    f7, f8, f9, f10 = a.images
    os.makedirs(a.out, exist_ok=True)
    res = {
        "fig7a": curves(f7, (60, 0, 720, 500), [8, 9, 10, 11, 12], [5, 4, 3, 2, 1], ["OE4", "OE3", "OE2", "OE1"]),
        "fig8a": curves(f8, (270, 0, 1150, 500), [8, 9, 10, 11, 12], [6, 5, 4, 3, 2, 1], ["OE3"],
                        legend=(830, 20, 1130, 135), drop_x=(4,)),
        "fig9a": curves(f9, (300, 0, 1170, 495), [14, 16, 18, 20], [4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5],
                        ["OE7"], legend=(330, 15, 615, 125)),
        "fig10a": squares(f10, (80, 0, 760, 490), [1, 2, 3, 4, 5], [8, 6, 4, 2], legend=(101, 11, 380, 110)),
        "fig10b": squares(f10, (830, 0, 1504, 490), [0.5, 1, 1.5, 2, 2.5, 3.0], [15, 10, 5],
                          legend=(903, 11, 1190, 110)),
    }
    for k, v in res.items():
        with open(os.path.join(a.out, k + ".json"), "w") as f:
            json.dump(v, f)
        n = len(v) if isinstance(v, list) else len(v["t_min"])
        print(f"{k}: {n} {'points' if isinstance(v, list) else 'pixel columns'}")


if __name__ == "__main__":
    main()
