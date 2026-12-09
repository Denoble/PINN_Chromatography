# Main results: five exhibits

The project's final results in three figures and two tables, the same ones used in the report and the slides.
All other figures in the repository are supporting material. Regenerate the copies here with
`python main_results/collect.py` after running the study scripts.

### Fig. 1 — The paper's training data are a smoothed solution of its own equation
![Fig. 1](fig1_training_data_vs_exact.png)

Outlet of the two held-out simulated runs: converged discontinuous-Galerkin solution (black, our ground truth,
`3_exact_reference_dg/`) against the paper's training data (the "workbook", orange dashed). The workbook's fronts
are 3–5× wider and early, like a ~200-cell finite-volume solution: relative L2 difference 0.125 (component 1,
Langmuir) and 0.067 (component 2, anti-Langmuir). Any model trained on these data inherits that error.
*Source: `4_simulation_study/figures/figP1_reference.png`.*

### Fig. 2 — The free-q\* loophole, made visible
![Fig. 2](fig2_field_M1_vs_M3.png)

Concentration over position (across) and time (up) inside the column for the held-out anti-Langmuir run:
exact DG, the paper's formulation M1 (q\* a free network output) and our M3 (q\* = c·f(c)), with outlet curves and
error maps. At the outlet all agree; inside, M1 splits the band into two pieces that add up to the right outlet
curve (field error 0.526 for this seed), while M3 matches the exact field (0.026).
*Source: `4_simulation_study/figures/figP3_field_c2.png`.*

### Table 1 — Simulation study (ground truth everywhere in the column)
See [`table1_simulation.md`](table1_simulation.md). Held-out run, mean ± SD over 5 seeds (B2: one deterministic
fit), against the exact DG solution: field error, learned-isotherm error, share of isotherm points within 5 %,
outlet error against DG and against the workbook. Key rows: component 2, M1 0.277 ± 0.158 field and 0.136
isotherm error (36 % within 5 %); **M3 0.042 ± 0.015 and 0.006 (100 %)**; trained on converged data,
**M3 0.013 / 0.034**, below the paper's reported 0.04. The data-only network B1 fits the outlet as well as any PINN
but has isotherm error ≈ 1. *Source: `4_simulation_study/figures/table_main.md` (every run:
`4_simulation_study/results/summary.md`).*

### Fig. 3 — Real measured chromatograms: held-out runs
![Fig. 3](fig3_real_heldout_runs.png)

Held-out runs OE3 (enantiomer 1) and OE7 (enantiomer 2) of Tröger's base: measured curve (black) against every
model (seed with the median error; error in brackets). PINNs with a fitted dispersion follow the measured peak;
the classical approach (ED model with the separately measured isotherm, grey) and the constrained models with
the published dispersion (light green) miss it; the Langmuir PINN peaks early on enantiomer 2, whose isotherm is
S-shaped. *Source: `5_real_data_study/figures/figR1_test_runs.png`.*

### Table 2 — Real-data study
See [`table2_real_data.md`](table2_real_data.md). All models, both enantiomers, 5 seeds: held-out error, learned
isotherm against the independently measured isotherm, isotherm spread, plate number, and whether the
independent exploration (`2_real_data_exploration/`) gives the same held-out error. Key rows: PANACHE (M1)
reproduces (0.027 on OE3, 0.075 on OE7; paper 0.03 and 0.08) but its q\* is a cloud (spread 0.8–1.1) and, if it may
fit the dispersion, it drives it to ~0 (≈ 10⁴–10⁵ plates); **M3 with fitted dispersion: 0.033 and 0.055, a single
isotherm with relative L2 difference 0.06 from the measured one, and physically sensible plate numbers (≈ 420 and
295)**; every PINN with a free or fitted dispersion beats the classical baseline (0.31 and 0.28). *Source: `5_real_data_study/figures/table_main_real.md`.*
