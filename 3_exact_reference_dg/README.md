# 3. Exact reference: discontinuous Galerkin solver

**Author: Gitansh Dandona.**

To grade a PINN *inside* the column we need the true answer everywhere, not only at the outlet. This folder
holds a high-order solver for the paper's simulated case study (one solute, Langmuir or anti-Langmuir isotherm)
and the checks that it is converged. Its solutions are the ground truth for every simulation metric in
`4_simulation_study/`.

**Method.** Nodal discontinuous Galerkin (Hesthaven & Warburton 2008): Legendre degree N = 3 on K = 1,000
elements (3,001 points over 25 cm), upwind flux for convection, local DG with alternating fluxes for
dispersion, SSP Runge–Kutta 3 in time, positivity-preserving limiter (Zhang & Shu 2010). About 2 minutes per
600-s experiment on one core; mass conserved to 10⁻¹¹.

**Checks.** On a linear-isotherm test with an exact solution the error falls with orders 2, 3, 4 for N = 1, 2, 3
(16× per halving of the elements at N = 3). On the paper's nonlinear problem the error at K = 500 is already
1.0 × 10⁻⁵ and 5.2 × 10⁻⁵ against K = 1,000.

**Finding.** The paper's training data (the "workbook") are a smoothed solution of its own equation: fronts
3–5× wider and early, like a ~200-cell finite-volume solution; held-out outlet differs from DG by 0.125 and 0.067.

| File | Content |
|---|---|
| `dg_one_solute.py` | DG solver for the 8 workbook runs → `data/dg/*.npz` (t, inlet, outlet, workbook outlet, full fields c and q*) |
| `dg_convergence.py` | Convergence studies: `--mode smooth` (exact solution), `--mode paper` (self-convergence) |
| `plot_workbook.py`, `plot_dg.py` | Paper-style plots of the workbook data and the DG solution, and their comparison |
| `figures/convergence_*.png` | Convergence plots |
| `figures/fig2_*.png`, `fig3a4a_*.png`, `fig3b4b_dg.png` | Workbook vs DG outlet curves and fields (paper Figs. 2–4 style) |

```bash
python 3_exact_reference_dg/dg_one_solute.py --run all        # writes data/dg/*.npz (already committed)
python 3_exact_reference_dg/dg_convergence.py --mode smooth
python 3_exact_reference_dg/dg_convergence.py --mode paper
python 3_exact_reference_dg/plot_workbook.py
python 3_exact_reference_dg/plot_dg.py
```

The workbook (`data/workbook/`, not committed) is needed for `--mode paper` and `plot_workbook.py`.
