# Converged DG reference solutions

**Computed by Gitansh Dandona** with `3_exact_reference_dg/dg_one_solute.py` (N = 3, K = 1,000).

One file per run of the paper's simulated case study: `train_c{1,2}_exp{1,2,3}.npz` (training runs) and
`test_c{1,2}.npz` (held-out runs) for component 1 (Langmuir) and component 2 (anti-Langmuir). Each holds the
time grid (0–600 s, 1 s), the inlet curve, the DG outlet, the workbook's outlet (`c_out_workbook`, from the
paper's Supporting Information), and the fields c(z, t) and q*(z, t) on 201 axial points. These are the ground truth for the
field and isotherm errors in `4_simulation_study/`.
