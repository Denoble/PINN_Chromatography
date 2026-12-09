# Real (experimental) chromatography data

Overload elution of the **pure enantiomers of Tröger's base** on **Chiralpak AD** (amylose
tris(3,5-dimethylphenylcarbamate) on silica), mobile phase pure 2-propanol, 1 mL/min, column
10 cm × 1 cm ID, total porosity 0.648. Measurements: Mihlbachler, Kaczmarski, Seidel-Morgenstern,
Guiochon, *J. Chromatogr. A* 955 (2002) 35–52. This is the experimental case study of the PANACHE
paper (Subraveti, Li, Prasad, Rajendran, *Ind. Eng. Chem. Res.* 62 (2023) 5929–5944, section 4).

| File | Content | Source |
|---|---|---|
| `enantiomer2_OE5-OE8_measured.csv` | Enantiomer 2 (more retained): inlet and **measured** outlet of runs OE5–OE8, 0–21 min every 0.04 min; injections 1.31 / 2.62 / 3.92 / 5.23 g/L for 2 min | Released by the paper's authors with their code (ChromPANACHE, GPL-3.0), converted from `source/ChromPANACHE_train_data.mat` |
| `enantiomer1_OE1-OE4_digitised.csv` | Enantiomer 1 (less retained): inlet and outlet of runs OE1–OE4, 0–12.5 min every 0.025 min; 5.52 g/L for 0.5 / 1 / 1.5 / 2 min | **Digitised** from the paper's Fig. 7(a) (OE1, OE2, OE4) and Fig. 8(a) (OE3) |
| `isotherms_measured_digitised.csv` | Independently **measured adsorption isotherms** of both enantiomers: 26 points (enantiomer 1), 16 points (enantiomer 2) | **Digitised** from the paper's Fig. 10 (red squares) |
| `real_data.json` | Column parameters, runs, train/test split, sources | |
| `source/` | Verbatim copy of the authors' `train_data.mat` and the GPL-3.0 licence it is distributed under | github.com/ArvindRajendran/ChromPANACHE, commit caf2448 |

Train/test split as in the paper: enantiomer 1 trains on OE1, OE2, OE4 and tests on **OE3**;
enantiomer 2 trains on OE5, OE6, OE8 and tests on **OE7**. Units: minutes, g/L.

**Digitisation** (`real/digitise/digitise_paper.py`): axes calibrated from the detected frame and tick
marks; curves traced column by column with an order-preserving assignment (a longer or more
concentrated injection never gives a lower outlet curve); isotherm squares found as connected red
components. **Validation:** the same method applied to the OE7 curve of Fig. 9(a) reproduces the
authors' released OE7 measurement to **0.6 % relative L2** (max. 0.05 g/L). The two independent
digitisations of OE3 (Figs. 7a and 8a) agree to 1.8 %. Processing of the enantiomer-1 curves
(baseline before 7.5 min, ordering, 5-point median filter) is described in `real/build_real_data.py`.

**Checks.** Outlet mass equals inlet mass within 0–6 % for all eight runs. Solving the ED model with
the measured isotherm gives the measured retention times (units and porosity consistent), but
it does not reproduce the peak shapes well (test errors 0.28–0.42, `real/ed_baseline.py`), as the
paper also notes for its isotherm model: the static isotherm measurement is an independent
reference for the learned isotherms, not an exact truth.

Rebuild from the sources: `python real/build_real_data.py`
(the digitised curves are in `real/digitise/out/`; to redo the digitisation see `real/digitise/digitise_paper.py`).
