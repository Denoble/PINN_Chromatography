# 2. Real-data exploration: PANACHE on measured chromatograms

**Author: Rajesh Shukla** (runs and analysis 3–5 December 2026; his own notes, kept unchanged in
`README_rajesh.md`, state that the runs were made with an AI assistant, Claude).

The first test of the PANACHE method on **real measurements**: overload-elution chromatograms of the two
enantiomers of Tröger's base on Chiralpak AD (Mihlbachler et al., *J. Chromatogr. A* 955 (2002) 35–52), as
digitised by the paper's authors. Each model learns from three runs and predicts the paper's held-out run
(OE3 for enantiomer 1, OE7 for enantiomer 2). Every number is a comparison with measured data.

**What it found** (one seed, 1234; two seeds for some enantiomer-2 runs):

- the paper's method reproduces on OE7 (relative L2 error 0.087 and 0.067; paper 0.08);
- PINNs with a built-in isotherm work, and assuming the Langmuir formula is worse than a learned monotone isotherm;
- warning signs inside the column: the free-q* PINN's "isotherm" is a cloud, not a curve; the plate count a PINN
  reports depends on the isotherm it assumes; the smallest training loss did not give the best prediction.

These observations motivated the exact-reference simulation study (`4_simulation_study/`) and were later re-run
with an independent code and five seeds in `5_real_data_study/`. The comparison of the two (same data, same
models) is in the report and in `5_real_data_study/README.md`.

## Files

| File | Content |
|---|---|
| `train_panache_torch.py` | PyTorch port of the authors' code (ChromPANACHE): same network (5 × 50, tanh), loss and SciPy L-BFGS-B optimiser run to convergence. Cases: `oe7` (authors' data file) and the simulated cases `sim_c1`, `sim_c2` (workbook) |
| `train_variants.py` | Model variants on both enantiomers: `free` (PANACHE), `langmuir` (q* = Hc/(1+bc)), `mono` (learned increasing isotherm), `data` (no physics); `--fit-dax` also fits the dispersion |
| `compare_variants.py` | Scores every run against the measured curves; q* spread inside the column; figures 08–12 |
| `make_figures.py`, `experiment_comparison.py` | Figures 00–07 (data, held-out predictions, isotherms, loss histories, fields; OE7 replication with residual) |
| `measured_shapes.py` | Peak shape statistics of all 16 measured curves in the workbook (including the racemic runs OE9–OE12) |
| `field_check.py` | Internal check of the simulated-case runs against a 200-cell finite-volume solution |
| `export_deck_curves.py`, `build_deck.py`, `build_deck_langmuir.js` | Build his slide decks from the results (need python-pptx / pptxgenjs; not needed to reproduce results) |
| `results/variants_vs_measured.csv` | **Main table:** every run, every measured curve: error, peak, timing, shape, fitted H, b, D and plate number |
| `results/interior_check.csv` | q* spread at equal c (single-valued isotherm or not) |
| `results/pinn_metrics.csv`, `pinn_vs_measured.csv`, `peak_shapes.csv`, `measured_shapes.csv`, `field_check.txt`, `deck_curves_*.csv` | Supporting tables |
| `results/*.npz`, `results/variants/*.npz` | Predictions, loss history, iteration count and wall time of each run |
| `results/*.pt`, `results/variants/*.pt` | Trained models |
| `results/*.log`, `results/variants/logs/` | Training logs (every run ends with "CONVERGENCE") |
| `figures/` | The 13 figures used in his slides |
| `superseded/` | Material he **withdrew** (a simulated tailing study); kept for the record, not to be cited |

## Running it in this repository

```bash
python 2_real_data_exploration/train_panache_torch.py oe7 --seed 1234
python 2_real_data_exploration/train_variants.py oe3 langmuir --fit-dax --seed 1234
python 2_real_data_exploration/compare_variants.py
```

Needs `torch`, `scipy`, `openpyxl`, `matplotlib` and the paper's workbook in `data/workbook/` (found
automatically). **Only change made when merging:** `train_panache_torch.py` also looks for the authors' data
file at `data/real/source/ChromPANACHE_train_data.mat`. Licence: the port derives from ChromPANACHE and is
therefore under GPL-3.0 (`data/real/source/LICENSE-ChromPANACHE-GPL-3.0.txt`).
