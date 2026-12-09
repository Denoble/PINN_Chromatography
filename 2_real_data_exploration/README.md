# 2. Real-data exploration: PANACHE on measured chromatograms (2026-12-03)

**Author: Rajesh Shukla.**

**Measured data are the ground truth.** Only Tröger's base curves are measurements (digitised); all
`sim_*`, DG results are simulations. Per-run values for all 16 measured curves are in
`results/measured_shapes.csv`. No general relation among retention, asymmetry and shape is claimed.
On OE7 the PINN's steepest fall is 2.08 against 2.81 g/L per min measured, and it goes slightly negative.

**Report only comparisons with experimental data.** The primary figure is `figures/07_pinn_vs_measured.png`.
Simulation outputs, `field_check.py` and the other figures are internal code checks, not results.

Run from this folder, in order:

    python train_panache_torch.py oe7      # also sim_c1, sim_c2 (CPU; capped here with --minutes 150, all converged first)
    python make_figures.py                 # figures/ and results/*.csv
    python measured_shapes.py              # all measured curves (run before build_deck.py)
    python experiment_comparison.py        # PINN against measured curves (run before build_deck.py)
    python build_deck.py                   # needs python-pptx; writes a _PANACHE copy of the deck

One seed (1234). PyTorch 2.14 CPU port of ChromPANACHE (GPL-3.0, so keep that licence if you share the port).

## Released code versus paper
- Needs TensorFlow 1.15 (`tf.contrib`) and MATLAB (`lhsdesign`).
- Ships only the enantiomer 2 case (train OE5, OE6, OE8; test OE7).
- One injection parameter (3 inputs), not both c0 and tau.
- No zero-gradient outlet condition in the loss; computes no test error.
- Our sim cases use t0 = 600 s (workbook), not the 800 s in SI Table S1, and H2 = 1.19 for the reference curve.

## Open problem
The OE7 model fits the outlet (relative L2 0.087) but its interior c field splits and q* is not a
single-valued function of c. Do not quote an experimental isotherm from this run.

## Variants added 2026-12-05 (open problems 1-3; Langmuir focus)
    python train_variants.py oe7|oe3 free|langmuir|mono|data [--fit-dax] --seed S --threads 2 --minutes 150
    python train_panache_torch.py oe7 --seed 2025
    python compare_variants.py           # results/variants_vs_measured.csv, interior_check.csv, figures 08-12
    python export_deck_curves.py         # results/deck_curves_*.csv
    node build_deck_langmuir.js          # writes a .pptx deck (needs pptxgenjs)

`langmuir` and `mono` compute q* from c through an isotherm, so q* is single-valued by construction.
`data` is the data-only baseline. `oe3` is enantiomer 1 (train OE1, OE2, OE4; test OE3) from the workbook.
Held-out relative L2: see results/variants_vs_measured.csv. Runs logged in results/variants/logs/.
Runs were made by Claude on 2026-12-05, not by a second team member.


## In this repository
- Data: the enantiomer-2 case (`oe7`) reads the authors' `train_data.mat`, found at
  `data/real/source/ChromPANACHE_train_data.mat` (the only code change made when the folder was added);
  the enantiomer-1 case (`oe3`) and the simulated cases read the paper's workbook, placed in `data/workbook/`.
- Needs `torch`, `scipy`, `openpyxl`, `matplotlib` (see `requirements.txt` at the repository root).
- `superseded/` holds material withdrawn by the author; it is kept for the record and is not cited.
- Licence: the port derives from ChromPANACHE and is under GPL-3.0
  (`data/real/source/LICENSE-ChromPANACHE-GPL-3.0.txt`).
