# PINNs for Chromatography: Reproducing and Fixing PANACHE, in Simulation and on Real Data

**CISC 889-010 Scientific Machine Learning, University of Delaware, Fall 2026: final project.**
Team: Gitansh Dandona, Stanley GodFrey, Rajesh Shukla.

**Question.** Can a physics-informed neural network (PINN) learn what happens *inside* a chromatography column,
and the adsorption isotherm that governs it, from what comes *out* of the column?

We reproduce **PANACHE** (Subraveti, Li, Prasad, Rajendran, *Ind. Eng. Chem. Res.* 62 (2023) 5929–5944), a PINN
that learns the isotherm from outlet data without assuming its formula, and go beyond it:

1. **On real measured chromatograms** the method reproduces, but warning signs appear inside the column: its
   "isotherm" is a cloud of values, not a curve, and the physical parameters it reports depend on what is assumed.
2. **With an exact reference** (a converged high-order discontinuous Galerkin solution) we show why: the paper's
   training data are a smoothed solution of its own equation, and with q\* as a free network output the inverse
   problem is underdetermined, so the PINN can match the outlet with wrong physics inside.
3. **A fix, M3: q\* = c · f(c)**, f a small positive network, makes q\* a genuine isotherm. In simulation it cuts the
   anti-Langmuir field error from 0.28 to 0.04 and the isotherm error from 0.14 to 0.006 on every seed. **On the real
   data** it predicts the held-out runs with errors 0.033 and 0.055 (paper: 0.03 and 0.08), with a single isotherm
   within a relative L2 difference of 0.06 of the independently measured one and physically sensible column efficiencies.

The five main results (three figures, two tables) are collected in [`main_results/`](main_results/).

---

## 1. The story and who did what

Each stage has its own folder with a README describing its content and authorship.

| Stage | Folder | What it established | By |
|---|---|---|---|
| 1. First PINN | [`1_first_pinn_prototype/`](1_first_pinn_prototype/) | A working two-solute PINN on synthetic data, with an adsorption network q\*(c): the idea behind M3 | Stanley GodFrey |
| 2. Real-data exploration | [`2_real_data_exploration/`](2_real_data_exploration/) | PANACHE ported to PyTorch and run on measured data with Langmuir, monotone and no-physics variants; the paper reproduces on OE7; warning signs inside the column | Rajesh Shukla |
| 3. Exact reference | [`3_exact_reference_dg/`](3_exact_reference_dg/) | Converged DG solver (4th-order verified); the paper's training data are smoothed | Gitansh Dandona |
| 4. Simulation study | [`4_simulation_study/`](4_simulation_study/) | 68 runs graded inside the column: the free-q\* loophole proved and observed; M3 fixes it | Gitansh Dandona |
| 5. Real-data study | [`5_real_data_study/`](5_real_data_study/) | 80 runs + classical baseline on measured data, independent of stage 2: confirms it where both ran, and M3 works on real data | Gitansh Dandona |

Supporting folders: [`data/`](data/) (all data, with sources), [`cluster/`](cluster/) (Slurm scripts for every reported
run), [`main_results/`](main_results/), [`report/`](report/), `presentation/`.

**Verified by two independent codes.** Stages 2 and 5 ran the same models on the same measured data with different
implementations (optimiser, initialisation, seeds). On enantiomer 2 they agree on the paper's replication, the
Langmuir failure, both monotone variants and the fitted dispersion values. Where they differ (enantiomer 1, and the
no-physics network), stage 5's five-seed results have the lower errors and match the paper.
Details: `5_real_data_study/results/comparison_with_exploration.md`, `5_real_data_study/figures/figR4_comparison.png`.

## 2. Problem

The equilibrium-dispersive (ED) model of a column, for one solute:

```math
\frac{\partial c}{\partial t} + F\,\frac{\partial q^{*}}{\partial t} + v\,\frac{\partial c}{\partial z} = D\,\frac{\partial^2 c}{\partial z^2},
\qquad F = \frac{1-\varepsilon}{\varepsilon},
```

c(z, t) is the dissolved concentration, q\*(c) the adsorbed amount in equilibrium with it (the isotherm), v the
interstitial velocity, D the apparent dispersion. **Inverse problem:** from the inlet and outlet concentrations of
three experiments, learn c(z, t) and q\*(c) and predict a fourth, unseen experiment.

| | Simulated case (paper, section 3) | Real case (paper, section 4) |
|---|---|---|
| System | One solute, Langmuir (component 1) or anti-Langmuir (component 2): q\* = Hc / (1 ± bc), H = 1 / 1.19\*, b = 0.1 | Pure enantiomers of Tröger's base on Chiralpak AD in 2-propanol (Mihlbachler et al. 2002) |
| Column | L = 25 cm, v = 0.2507 cm/s, ε = 0.4, D = 8.7 × 10⁻⁴ cm²/s, 0–600 s | L = 10 cm, u = 1.965 cm/min, ε = 0.648, D = 0.1071 cm²/min (published) or fitted |
| Runs | Train 3, test 1 per component (pulse length or feed varies) | Enantiomer 1: OE1, OE2, OE4 → **OE3**; enantiomer 2: OE5, OE6, OE8 → **OE7** |
| Ground truth | Exact DG solution everywhere in the column | Measured outlet curves; separately measured isotherm points |

\* The paper's Table S1 lists H = 2 for component 2; its data are reproduced only with H ≈ 1.19 (see *Known issues*).

## 3. Methods

| Model | Description |
|---|---|
| **Exact reference** | Nodal DG, degree N = 3, K = 1,000 elements, upwind convection, LDG dispersion, SSP-RK3, positivity limiter; orders 2/3/4 verified on an exact solution |
| **Classical baseline** (real data) | ED model solved with the separately measured isotherm (finite volumes), D published or fitted on the training runs |
| **B1** no physics | The same network, PDE loss switched off |
| **B2** Gaussian process | (simulation) RBF kernel on (t, ζ) → outlet c |
| **M1** PANACHE | Network (z/L, t/t₀, ζ) → (c/c⁰, q\*/c⁰); loss = initial + inlet + λ·outlet + PDE residual, λ = 1; 5,000 Latin-hypercube points per run; Adam (300) then L-BFGS (≤ 6,000) |
| **M2** adaptive weights | (simulation) M1 with learning-rate-annealing loss weights (Wang, Teng & Perdikaris 2021) |
| **Langmuir PINN** | (real data) q\* = Hc/(1 + bc), H and b learned |
| **Monotone PINN** | (real data) q\*(c) = ∫₀ᶜ s, s > 0 a small network: increasing, no formula |
| **M3** ours | q\* = c · softplus(g(c)), g a 2 × 32 network: q\* depends on c only |

ζ is the injection parameter that varies between runs. On real data, every model is run with the published
dispersion and with D learned (suffix "D"). Networks: 5 × 100 tanh (simulation, as in the paper), 5 × 50 (real
data, as in the paper). **Metrics** (held-out run): relative L2 error of the outlet against the truth (DG or
measured); in simulation also the whole field c(z, t) and the isotherm against DG; on real data the learned
isotherm against the measured isotherm points, the isotherm *spread* (0 for a single curve) and the plate number
N = uL/(2D). Every PINN is trained with 5 seeds; tables give mean ± SD.

## 4. Main results

**Simulation (Table 1; ground truth inside the column).**

| Comp. | Model | Field error | Isotherm error | Within 5 % | Outlet error |
|---|---|---|---|---|---|
| 2 | B1 no physics | 0.664 ± 0.106 | 1.030 ± 0.218 | 1 % | 0.068 ± 0.005 |
| 2 | M1 PANACHE | 0.277 ± 0.158 | 0.136 ± 0.098 | 36 % | 0.080 ± 0.008 |
| 2 | M2 adaptive | 0.343 ± 0.047 | 0.163 ± 0.028 | 18 % | 0.081 ± 0.012 |
| 2 | **M3 ours** | **0.042 ± 0.015** | **0.006 ± 0.003** | **100 %** | **0.044 ± 0.024** |
| 1 / 2 | M3 trained on DG data | 0.013 / 0.034 | 0.002 / 0.007 | 100 % | 0.015 / 0.033 |

Workbook training data, against DG; component 1 and DG-trained rows: `main_results/table1_simulation.md`.

**Real data (Table 2; held-out error against the measured curve).**

| Model | OE3 | OE7 | Isotherm vs measured | Spread | Plates N |
|---|---|---|---|---|---|
| Classical: ED + measured isotherm, D fitted | 0.313 | 0.284 | (uses it) | 0 | 608 / 271 |
| B1 no physics | 0.030 ± 0.018 | 0.091 ± 0.017 | ≈ 1 | 1.3 / 4.5 | – |
| M1 PANACHE, published D | 0.027 ± 0.007 | 0.075 ± 0.017 | 0.17 / 0.28 | 0.8 / 1.1 | 92 |
| M1, D fitted | 0.022 ± 0.005 | 0.066 ± 0.007 | 0.08 / 0.25 | 0.2 / 0.5 | ≈ 10⁴–10⁵ |
| Langmuir, D fitted | 0.036 ± 0.003 | 0.264 ± 0.016 | 0.06 / 0.08 | 0 | 434 / 252 |
| Monotone, D fitted | 0.040 ± 0.012 | 0.064 ± 0.040 | 0.06 / 0.06 | 0 | 433 / 295 |
| M3 / monotone, published D | 0.30 | 0.32 | 0.08 / 0.06 | 0 | 92 |
| **M3, D fitted** | **0.033 ± 0.004** | **0.055 ± 0.025** | **0.06 / 0.06** | **0** | **423 / 295** |

Paper: 0.03 (OE3), 0.08 (OE7). Full table with all columns: `main_results/table2_real_data.md`.

**Findings.**
- **Outlet error alone does not test the physics**, in simulation and on real data: the no-physics network fits
  the held-out outlet about as well as the PINNs, but its isotherm is meaningless.
- **The paper's formulation has a loophole.** With q\* free, the PINN can reproduce the outlet with a wrong
  interior (Fig. 2) and a q\* that is not a function of c. In simulation this costs 0.28 field error and 0.14
  isotherm error on component 2, depending on the seed (0.11–0.53); training on exact data does not help
  (0.275 ± 0.197). On real data its q\* is a cloud (spread 0.8–1.1), and, when allowed to fit the dispersion, it
  drives it towards zero: the free q\* absorbs the band broadening, an unphysical 10⁴–10⁵ plates.
- **M3 closes it.** One isotherm, on every seed: field error 0.042 and isotherm 0.006 in simulation (0.013 / 0.034
  on exact data, below the paper's 0.04); on real data 0.033 / 0.055 held-out error, a relative L2 difference of
  0.06 from the separately measured isotherm, and 423 / 295 plates, the same order as the classical fit (608 / 271).
- **Constraining the shape helps; assuming a formula can hurt.** The Langmuir PINN fails on enantiomer 2 (0.264),
  whose measured isotherm is S-shaped; the monotone PINN and M3 do not.
- **The dispersion matters for constrained models.** With the published D = 0.1071 cm²/min (92 plates), M3 and the
  monotone PINN cannot fit the data (≈ 0.30); with D fitted they work. The free-q\* model hides a wrong D.
- **The paper's simulated training data are smoothed** (Fig. 1): 0.125 / 0.067 outlet difference from the exact
  solution, larger than the accuracy the paper targets.
- **Adaptive loss weights (M2), longer training and float64 did not help** M1.
- **Every PINN with a free or fitted dispersion beats the classical approach** (measure the isotherm, then
  simulate: 0.28–0.42 held-out error).

## 5. Repository layout

```
README.md                    this file
requirements.txt             Python dependencies
main_results/                the five main exhibits (Figs. 1-3, Tables 1-2) and their captions
1_first_pinn_prototype/      Stanley: chromatography_pinn.ipynb (two-solute PINN, synthetic data)
2_real_data_exploration/     Rajesh: PANACHE port, model variants, results, logs, figures (README_rajesh.md: his notes)
3_exact_reference_dg/        DG solver, convergence studies, data figures
4_simulation_study/          panache_pinn.py (B1, M1, M2, M3), b2_gp.py, summarize.py, presentation_figs.py,
                             results/ (one folder per run), figures/
5_real_data_study/           realdata.py, real_pinn.py, ed_baseline.py, summarize_real.py, real_figs.py,
                             compare_with_exploration.py, table_main_real.py, build_real_data.py, digitise/,
                             results/ (one folder per run), figures/
cluster/                     Slurm scripts and job lists (the saved configuration of every reported run)
data/                        synthetic/, workbook/ (not committed), dg/, real/ (each with a README)
report/                      report.tex and figures
presentation/                final slides (PDF)
```

Every run folder holds `metrics.json` (full configuration, timings, all metrics), `history.json` (loss history)
and figures; real-data runs also `curves.npz` (outlet curves and isotherm points used by the figures).
`predictions.npz` and model checkpoints of stages 4–5 are not committed (size); rerunning a configuration recreates them.

## 6. Reproducing the results

All commands run from the repository root.

**Environment.**
```bash
conda create -n pinnchrom python=3.11 -y && conda activate pinnchrom
pip install -r requirements.txt
```
On Windows with Anaconda the scripts set `KMP_DUPLICATE_LIB_OK=TRUE` (duplicate OpenMP runtime).

**Data.** Everything needed is committed except the paper's Supporting-Information workbook (publisher's file):
download *training data for PINN.xlsx* as described in `data/workbook/README.md` and place it in `data/workbook/`.
It is needed only to regenerate `data/dg/`, for the data figures, and for stage 2; the PINNs of stages 4 and 5
read committed copies of the data (`data/dg/*.npz`, `data/real/*.csv`). How the real data were built and checked
(authors' released file; our digitisation, within 2 % of the authors' workbook): `data/real/README.md`.

**Stage 3: exact reference** (minutes; `data/dg/` is already committed)
```bash
python 3_exact_reference_dg/dg_one_solute.py --run all
python 3_exact_reference_dg/dg_convergence.py --mode smooth     # and --mode paper
python 3_exact_reference_dg/plot_workbook.py && python 3_exact_reference_dg/plot_dg.py
```

**Stage 4: simulation study** (one run 25–130 min on 8 cores; 68 runs on a cluster)
```bash
python 4_simulation_study/panache_pinn.py --comp 2 --seed 0 --quick                    # 1-minute smoke test
python 4_simulation_study/panache_pinn.py --comp 2 --seed 0 --q-model isotherm          # one M3 run
sbatch cluster/run_round1.slurm && sbatch cluster/run_round2.slurm                     # all reported runs
python 4_simulation_study/summarize.py --all-runs                                     # results/summary.md
python 4_simulation_study/presentation_figs.py                                        # Figs. 1-2, Table 1
```

**Stage 5: real-data study** (one run 1–110 min on 8 cores, typically 20–50; 80 runs on a cluster; baseline 10 s)
```bash
python 5_real_data_study/real_pinn.py --enant 2 --model m3 --fit-D --quick             # smoke test
python 5_real_data_study/ed_baseline.py                                                # classical baseline
sbatch cluster/run_real.slurm                                                          # all 80 runs
python 5_real_data_study/summarize_real.py && python 5_real_data_study/real_figs.py     # table, Fig. 3
python 5_real_data_study/compare_with_exploration.py --workbook "data/workbook/training data for PINN.xlsx"
python 5_real_data_study/table_main_real.py                                            # Table 2
python main_results/collect.py
```
Without a cluster: `powershell -ExecutionPolicy Bypass -File 5_real_data_study\run_laptop.ps1 -Seeds 1`.

**Stage 2: exploration** (needs the workbook): see `2_real_data_exploration/README.md`.

**Saved configurations.** `cluster/jobs_round1.txt`, `jobs_round2.txt` and `jobs_real.txt` list the exact options of
every reported run, one per line; each run's `metrics.json` also records its full configuration and seed.

## 7. Limitations and known issues

- **One held-out run per case**, as in the paper; results are mean ± SD over 5 seeds, not over held-out runs.
- **Nothing is measured inside a real column**, so interior errors can be measured only in simulation; on real data
  the learned isotherm is compared with a separately measured (static) isotherm, which itself does not reproduce
  the elution curves exactly with the ED model (classical baseline 0.28–0.42). It is an independent reference,
  not exact truth.
- **Real data are digitised:** enantiomer 2 by the paper's authors; enantiomer 1 and the isotherm points by us
  (within 0.6 % of the authors' curve where both exist, within 1.5–2.6 % of their workbook for enantiomer 1).
  Scoring against the workbook instead changes the OE3 errors by at most 0.005.
- **The paper's reported 0.04 is against its own unpublished reference**; ours is against a converged solution, a
  stricter comparison.
- **Single solutes only.** Two-solute data exist (racemic runs OE9–OE12 in the workbook; stage 1's prototype), but
  M3 was not extended to mixtures.
- **H₂ for the simulated case:** the paper lists H = 2; the data are consistent with H ≈ 1.19, which we use.
- **Seeds are not portable across PyTorch versions** (the same seed gave M1 field errors 0.57 and 0.28 on two
  machines), a further sign of M1's ill-posedness; M3 is stable across seeds.
- **Cluster:** 21 of the 80 real-data tasks ran on crowded nodes and were rerun on exclusive nodes with unchanged
  settings; two simulation M2 runs needed a 6-hour limit. Simulation round-1 per-run logs were not kept (each
  run's `history.json` is).
- **Stage 1's synthetic set-up** (isotherm form, Danckwerts inlet, 800 s) differs from the paper's; it is a prototype
  and not used for the reported results.
- **Stage 2 used one or two seeds** and a different optimiser schedule; where it differs from stage 5 (enantiomer 1,
  no-physics network), the five-seed results are the ones reported.

## 8. Use of AI tools

Code, analysis, figures and documentation were developed with the help of Claude (Anthropic), used as a
programming and writing assistant. All experiments were run, checked and interpreted by the team.

## References

- S. G. Subraveti, Z. Li, V. Prasad, A. Rajendran, "Can a computer 'learn' nonlinear chromatography?",
  *Ind. Eng. Chem. Res.* 62 (2023) 5929–5944 (PANACHE). Supporting-Information workbook; authors' code ChromPANACHE (GPL-3.0).
- K. Mihlbachler, K. Kaczmarski, A. Seidel-Morgenstern, G. Guiochon, *J. Chromatogr. A* 955 (2002) 35–52 (the measurements).
- M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks", *J. Comput. Phys.* 378 (2019) 686–707.
- S. Wang, Y. Teng, P. Perdikaris, *SIAM J. Sci. Comput.* 43 (2021) A3055–A3081 (adaptive loss weights).
- J. S. Hesthaven, T. Warburton, *Nodal Discontinuous Galerkin Methods*, Springer, 2008.
- X. Zhang, C.-W. Shu, *J. Comput. Phys.* 229 (2010) 3091–3120 (positivity-preserving limiter).
