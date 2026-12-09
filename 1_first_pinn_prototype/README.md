# 1. First PINN prototype (two solutes, synthetic data)

**Author: Stanley GodFrey.** Later fixes to the data loading (training on outlet curves, removing duplicated
rows) by Gitansh Dandona.

The project's first working physics-informed neural network for chromatography, written before the
team turned to the PANACHE paper's own case studies. It treats a **binary mixture** (two competing solutes)
with the equilibrium-dispersive model and uses two networks:

- a **concentration network** (z, t, feed conditions) → (c₁, c₂);
- an **adsorption network** c → q*, so the adsorbed amount is computed *from* the concentration.

The second idea, making q* a function of c instead of a free output, is the origin of the constrained model
**M3** (q* = c · f(c)) used in `4_simulation_study/` and `5_real_data_study/`.

| File | Content |
|---|---|
| `chromatography_pinn.ipynb` | Data checks, dimensionless inputs, the two networks, PDE residual with automatic differentiation, Danckwerts inlet and zero-gradient outlet losses, training and evaluation on untouched test runs |

Data: `data/synthetic/` (32 runs from a finite-volume solver with a competitive binary Langmuir isotherm,
1 % noise; see `data/synthetic/README.md`), read through `DATA_DIR = "../data/synthetic"`:

```bash
jupyter notebook 1_first_pinn_prototype/chromatography_pinn.ipynb
```

**Limits.** The synthetic set-up (isotherm form, 80 cells, Danckwerts inlet, 800 s) differs from the paper's
case studies, so this notebook is a prototype and is not used for the reported results. The two-solute problem
with real data (the racemic runs OE9–OE12 in the paper's workbook) is future work.
