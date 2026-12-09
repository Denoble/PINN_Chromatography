# 4. Simulation study: the free-q* loophole and its fix (M3)

**Code, runs and analysis: Gitansh Dandona.** Builds on the PANACHE formulation (Subraveti et al. 2023), on
Stanley GodFrey's first PINN (`1_first_pinn_prototype/`), and on his idea of computing the adsorbed amount from
the concentration, which became M3. The questions it answers were raised by Rajesh Shukla's real-data
exploration (`2_real_data_exploration/`).

The paper's simulated case study, where the true isotherm is known, graded against the exact DG solution
(`3_exact_reference_dg/`) everywhere in the column. Each model learns from three runs and predicts a fourth.

| Model | What it is | Question |
|---|---|---|
| B1 | Same network, no physics (PDE weight 0) | Is physics needed? |
| B2 | Gaussian process on the outlet | Classical surrogate baseline |
| M1 | PANACHE: q* is a free network output | Does the paper reproduce? |
| M2 | M1 with adaptive loss weights | Does better training fix it? |
| M3 | **q* = c · softplus(g(c))**, g a 2 × 32 network | Does the constraint fix it? |

**Result.** At the outlet all models look good. Inside the column the paper's model can split the band and
learn a different "isotherm" for each run (component 2 field error 0.28 ± 0.16, isotherm 0.14); M3 gets
0.042 ± 0.015 and 0.006, on every seed, and 0.013 / 0.034 when trained on converged data (paper: 0.04).
Full table: `figures/table_main.md`; every run: `results/summary.md`.

| File / folder | Content |
|---|---|
| `panache_pinn.py` | Train and evaluate one PINN (B1, M1, M2, M3), on the workbook or on DG data |
| `b2_gp.py` | Gaussian-process baseline B2 |
| `summarize.py` | All runs → `results/summary.md` and `.csv` (mean ± SD over seeds) |
| `presentation_figs.py` | Figures P1–P4 and the main table (needs `predictions.npz`, not committed; rerun a configuration to recreate) |
| `results/<model>_comp<k>_<data>_seed<s>/` | One folder per cluster run (66 PINN runs + 2 GP fits): `metrics.json`, `history.json`, figures |
| `results/early_local_runs/` | First laptop runs, before the cluster study (not used in the tables) |
| `figures/` | figP1 (workbook vs DG), figP2 (every seed), figP3 (fields), figP4 (isotherms), `table_main.md` |

```bash
python 4_simulation_study/panache_pinn.py --comp 2 --seed 0 --adam 300 --lbfgs 6000            # M1
python 4_simulation_study/panache_pinn.py --comp 2 --seed 0 --q-model isotherm                   # M3
#   B1: --pde-weight 0   M2: --adaptive   train on DG data: --train-data dg   smoke test: --quick
python 4_simulation_study/b2_gp.py --comp 2
sbatch cluster/run_round1.slurm && sbatch cluster/run_round2.slurm                              # all runs
python 4_simulation_study/summarize.py --all-runs
python 4_simulation_study/presentation_figs.py
```

One run takes 25–130 minutes on 8 CPU cores.
