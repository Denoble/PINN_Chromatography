# PINNs for Chromatography: Reproducing and Fixing PANACHE

**CISC 889-010 Scientific Machine Learning, University of Delaware, Fall 2026: final project**

Team: Gitansh Dandona, Stanley GodFrey, Rajesh Shukla

We reproduce **PANACHE** (Subraveti, Li, Prasad, Rajendran, *Ind. Eng. Chem. Res.* 62 (2023) 5929–5944), an
isotherm-agnostic physics-informed neural network (PINN) that learns the adsorption isotherm of a
chromatography column from outlet concentration data. We go beyond reproduction in three ways:

1. **A converged high-order reference.** A nodal discontinuous Galerkin (DG) solver shows that the paper's
   training data (the "workbook") are a numerically smoothed solution of its own PDE.
2. **A diagnosis.** With the adsorbed amount q\* as a free network output (the paper's formulation), the inverse
   problem is underdetermined: the PINN can match the outlet data with a wrong interior field and an "isotherm"
   that is not a function of c.
3. **A fix (M3).** Writing q\* = c · f(c), with f a small positive network, makes q\* a genuine isotherm. For the
   anti-Langmuir component the field error drops from 0.28 to 0.04 and the isotherm error from 0.14 to 0.006,
   on every seed. Trained on converged data, M3 reaches field errors of 0.013 (component 1) and 0.034
   (component 2), below the paper's reported 0.04.

**Report:** [`report/report.pdf`](report/report.pdf), a 16-page write-up of the simulation study (LaTeX source in `report/`).
**Presentation:** [`presentation/Final_Presentation.pdf`](presentation/Final_Presentation.pdf), the 52-slide final presentation,
covering the physics, the PINN methods, real measured chromatograms and the simulation study.

## Project overview: three phases

The project asks one question: *can a PINN learn what happens inside a chromatography column from what comes out of it?*

| Phase | Data | What it showed |
|---|---|---|
| **1. Real chromatograms** | Measured overloaded-elution chromatograms of the two enantiomers of Tröger's base on Chiralpak AD (Mihlbachler et al., *J. Chromatogr. A* 955 (2002) 35–52; digitised in the PANACHE paper). Train on three runs, predict a held-out fourth (OE3, OE7). | The PANACHE replication reaches 0.087 / 0.067 relative L2 error on held-out OE7 (two seeds; published 0.08). Adding physics cuts the OE3 error from 1.624 (data only) to 0.073. A monotone-isotherm PINN beats a Langmuir PINN on all 8 runs. Warning signs inside the column: the free-q\* PINN's "isotherm" is not single-valued (spread 0.52 vs 0.03 with a built-in isotherm), the smallest training loss did not give the best prediction, and the plate count the PINN reports (92, 270 or 303) depends on the assumed isotherm. Nothing is measured inside a real column, so these cannot be checked on real data. |
| **2. Simulation with an exact reference** (this repository's code) | The paper's simulated single-solute case study, with a converged DG solution as ground truth everywhere in the column. | Sections 1–3 below: the workbook data are smoothed, the free-q\* formulation is underdetermined, and M3 (q\* = c · f(c)) fixes it. |
| **3. Two solutes** | Exploratory binary-mixture PINN (`chromatography_pinn.ipynb`). | The constrained form of q\* that became M3 was first written for the two-solute model. |

Phase 1 was led by R. Shukla and its first results are in the presentation. The repository now contains the
real data and code to redo Phase 1 reproducibly, with five seeds, a classical baseline and M3:
`data/real/` (measured chromatograms and measured isotherms, see `data/real/README.md`) and `real/`
(see `real/README.md` and section 5.6).


---

## 1. Problem

The equilibrium-dispersive (ED) model of a chromatography column, for one component:

```math
\frac{\partial c}{\partial t} + F\,\frac{\partial q^{*}}{\partial t} + v\,\frac{\partial c}{\partial z} = D\,\frac{\partial^2 c}{\partial z^2},
\qquad q^{*}(c) = \frac{H\,c}{1 + p\,b\,c},
\qquad F = \frac{1-\varepsilon}{\varepsilon}
```

| Quantity | Value |
|---|---|
| Column length L | 25 cm |
| Interstitial velocity v | 0.2507 cm/s |
| Porosity ε (F = 1.5) | 0.4 |
| Axial dispersion D | 8.7 × 10⁻⁴ cm²/s (Péclet ≈ 7,200) |
| Time window | 0–600 s, sampled every 1 s |
| Component 1 (Langmuir, p = +1) | H = 1, b = 0.1; runs differ in pulse length τ = 96.5, 21.2, 44.3 s (train), 50 s (test) |
| Component 2 (anti-Langmuir, p = −1) | H = 1.19\*, b = 0.1; runs differ in feed c⁰ = 2.087, 3.387, 0.715 mg/mL (train), 1.5 mg/mL (test) |

\* The paper's Table S1 lists H = 2 for component 2, but the workbook data are reproduced only with H ≈ 1.19
(this also matches the paper's Fig. 5b). See *Known issues*.

The **inverse problem**: given inlet and outlet concentrations of three experiments, learn the field c(z, t) and
the isotherm q\*(c), and predict a fourth, unseen experiment.

## 2. Methods

| Model | Description | Code |
|---|---|---|
| **B0** reference | Nodal DG, Legendre degree N = 3, K = 1,000 elements, upwind convection, LDG diffusion with alternating fluxes, SSP-RK3. Verified orders 2/3/4 on an exact solution; ≈ 4th order on the paper problem. Used as ground truth for every metric. | `dg_solver/` |
| **B1** data only | The PINN network with the PDE loss switched off | `m1/panache_pinn.py --pde-weight 0` |
| **B2** Gaussian process | Constant × anisotropic RBF + white noise on (t, ζ) → outlet c | `m1/b2_gp.py` |
| **M1** PANACHE | Network (z/L, t/t₀, ζ) → (c/c⁰, q\*/c⁰), 5 × 100 tanh; loss = IC + inlet + λ·outlet + PDE residual (5,000 Latin-hypercube points per run); Adam then L-BFGS | `m1/panache_pinn.py` |
| **M2** adaptive weights | M1 + learning-rate-annealing loss weights (Wang, Teng & Perdikaris 2021); variant `--adapt-stat mean` | `m1/panache_pinn.py --adaptive` |
| **M3** ours | M1 with q\* = c · softplus(g(c)), g a 2 × 32 network: q\* depends on c only | `m1/panache_pinn.py --q-model isotherm` |

ζ is the injection parameter that varies between experiments (τ/100 s for component 1, c⁰/3.5 mg/mL for
component 2), so one network covers all experiments.

**Metrics** (on the held-out test run, against the converged DG solution): relative L2 error of the whole field
c(z, t); relative L2 error of the inferred isotherm and the share of points within ±5 % of the truth; relative L2
error of the outlet curve against DG and against the workbook. Every model is trained with 5 seeds.

## 3. Results

Test runs, mean ± SD over 5 seeds (B2: one deterministic fit). "Training data" is the outlet data the model saw:
the paper's workbook or our converged DG solution. Full table: `figures/presentation/table_main.md`;
every run (66 PINN runs + 2 GP fits): `results/darwin/summary.md`.

| Comp. | Model | Training data | Field vs DG | Isotherm error | Isotherm within 5 % | Outlet vs DG | Outlet vs workbook |
|---|---|---|---|---|---|---|---|
| 1 | B2 (GP) | workbook | – | – | – | 0.136 | 0.041 |
| 1 | B1 (no PDE) | workbook | 0.196 ± 0.127 | 1.156 ± 0.578 | 1 % | 0.138 ± 0.012 | 0.023 ± 0.011 |
| 1 | M1 (paper) | workbook | 0.108 ± 0.013 | 0.019 ± 0.002 | 89 % | 0.135 ± 0.006 | 0.023 ± 0.008 |
| 1 | M2 (adaptive) | workbook | 0.179 ± 0.087 | 0.043 ± 0.017 | 70 % | 0.132 ± 0.009 | 0.020 ± 0.008 |
| 1 | **M3 (ours)** | workbook | **0.100 ± 0.011** | **0.012 ± 0.001** | **100 %** | 0.160 ± 0.009 | 0.077 ± 0.003 |
| 1 | M1 (paper) | DG | 0.070 ± 0.009 | 0.011 ± 0.003 | 90 % | 0.043 ± 0.028 | 0.107 ± 0.015 |
| 1 | **M3 (ours)** | DG | **0.013 ± 0.004** | **0.002 ± 0.001** | **100 %** | **0.015 ± 0.005** | 0.125 ± 0.002 |
| 2 | B2 (GP) | workbook | – | – | – | 0.306 | 0.279 |
| 2 | B1 (no PDE) | workbook | 0.664 ± 0.106 | 1.030 ± 0.218 | 1 % | 0.068 ± 0.005 | 0.021 ± 0.008 |
| 2 | M1 (paper) | workbook | 0.277 ± 0.158 | 0.136 ± 0.098 | 36 % | 0.080 ± 0.008 | 0.039 ± 0.008 |
| 2 | M2 (adaptive) | workbook | 0.343 ± 0.047 | 0.163 ± 0.028 | 18 % | 0.081 ± 0.012 | 0.035 ± 0.016 |
| 2 | **M3 (ours)** | workbook | **0.042 ± 0.015** | **0.006 ± 0.003** | **100 %** | **0.044 ± 0.024** | 0.065 ± 0.008 |
| 2 | M1 (paper) | DG | 0.275 ± 0.197 | 0.137 ± 0.112 | 44 % | 0.051 ± 0.008 | 0.070 ± 0.005 |
| 2 | **M3 (ours)** | DG | **0.034 ± 0.013** | **0.007 ± 0.004** | **100 %** | **0.033 ± 0.014** | 0.068 ± 0.003 |

The paper reports a field error of 0.04 against its own (unpublished, smoothed) reference.

**Main findings**

- **The workbook data are smoothed.** Their fronts are 3–5× wider than the converged solution, similar to a
  ~200-cell finite-volume solution; the test-run outlet differs from DG by 0.125 (comp. 1) and 0.067 (comp. 2)
  (`figures/presentation/figP1_reference.png`, `figures/convergence_*.png`).
- **The published formulation is unreliable for component 2.** M1's field error ranges from 0.11 to 0.53 across
  seeds; its q\* follows a different curve for each experiment (`figP3_field_c2.png`, `figP4_isotherm.png`).
  Training M1 on the clean DG data does not help (0.275 ± 0.197), so the cause is the formulation, not the data.
- **M3 fixes it.** Component-2 field error 0.042 ± 0.015 and isotherm error 0.006, on every seed
  (`figP2_seeds.png`). M3's outlet is closer to the true (DG) solution than the data it was trained on.
- **With converged training data, M3 beats the paper's reported accuracy on both components:** field error
  0.013 ± 0.004 (comp. 1) and 0.034 ± 0.013 (comp. 2), isotherm error ≤ 0.007, against a stricter reference.
  On the workbook data, M3's component-1 error (≈ 0.10) is limited by the smoothing of the data, not by the method.
- **Outlet error alone is not a test of physics.** The data-only network B1 fits the test outlet as well as any
  PINN but has an isotherm error of about 1.
- **Adaptive loss weighting (M2) did not help** here: field errors are equal or worse and PDE residuals 20× larger.
- Longer L-BFGS (`M1long`) and float64 (`M1fp64`) stay within M1's seed-to-seed spread (`results/darwin/summary.md`).

## 4. Repository layout

```
PINN_Chromatography/
├── README.md                  this file
├── requirements.txt           Python dependencies
├── dg_solver/
│   ├── dg_one_solute.py       DG reference solver for the 8 workbook runs -> data/dg/*.npz
│   └── dg_convergence.py      convergence study (exact smooth test and paper problem)
├── data/
│   ├── workbook/README.md     how to obtain the paper's workbook (the .xlsx is not included)
│   ├── dg/                    converged DG solutions: t, c_in, c_out, workbook outlet, full field C, Q
│   └── synthetic/             exploratory binary data used by the notebook (see Known issues)
├── m1/
│   ├── panache_pinn.py        PINN training + evaluation: B1, M1, M2, M3
│   ├── b2_gp.py               Gaussian-process baseline B2
│   └── summarize.py           collects results/*/metrics.json into a table
├── plots/
│   ├── plot_workbook.py       paper-style plots of the workbook data
│   ├── plot_dg.py             paper-style plots of the DG data, DG vs workbook
│   └── presentation_figs.py   figures P1–P4 and the main results table
├── darwin/                    Slurm scripts and job lists used on the DARWIN cluster
├── results/
│   ├── darwin/                all cluster runs: metrics.json, history.json and figures per run, summary.md/.csv
│   ├── B2_comp*_workbook_seed0/   GP baseline
│   └── M1_comp2_workbook_seed0/   one laptop run (PyTorch 2.x on Windows)
├── figures/                   data and convergence figures; figures/presentation/ = final figures
├── report/                    project report: report.pdf, LaTeX source report.tex and its figures
├── presentation/              final presentation (PDF)
├── data/real/                 measured chromatograms and isotherms of Tröger's base enantiomers (real data)
├── real/                      real-data study: PINNs and ED baseline on measured data, summary, figures
└── chromatography_pinn.ipynb  exploratory binary-mixture PINN (see Known issues)
```

Each run folder `results/<tag>_comp<k>_<data>_seed<s>/` holds `metrics.json` (configuration, timings and all
metrics), `history.json` (loss history) and `elution.png`, `field_test.png`, `isotherm.png`, `loss.png`.
`predictions.npz` and `model.pt` are not committed because of their size; rerunning a configuration recreates them.

## 5. Reproducing the results

All commands run from the repository root.

### 5.1 Environment

```bash
conda create -n pinnchrom python=3.11 -y
conda activate pinnchrom
pip install -r requirements.txt     # numpy scipy pandas openpyxl matplotlib scikit-learn torch jupyter
```

Tested with PyTorch 2.x on Windows 11 (CPU) and PyTorch 2.6 on the DARWIN cluster (Linux, CPU). On Windows with
Anaconda, `panache_pinn.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` to avoid a duplicate OpenMP runtime error.

### 5.2 Data

1. Obtain the paper's workbook `training data for PINN.xlsx` as described in `data/workbook/README.md` and place
   it in `data/workbook/`. It is needed only to regenerate `data/dg/` and the workbook plots. For convenience,
   `data/dg/*.npz` already contains the workbook's inlet and outlet curves (array `c_out_workbook`), which are
   the authors' public Supporting Information data (Subraveti et al., 2023), alongside our DG solution; the PINN scripts read them from there.
2. Regenerate the converged DG reference (already committed in `data/dg/`):
   ```bash
   python dg_solver/dg_one_solute.py --run all          # K=1000, N=3 by default; writes data/dg/*.npz
   ```
3. Convergence study and data figures:
   ```bash
   python dg_solver/dg_convergence.py --mode smooth     # exact solution, orders 2/3/4
   python dg_solver/dg_convergence.py --mode paper      # self-convergence on the paper problem
   python plots/plot_workbook.py
   python plots/plot_dg.py
   ```

### 5.3 Training one model

```bash
# paper's formulation (M1), component 2, seed 0, the schedule used for all reported runs
python m1/panache_pinn.py --comp 2 --seed 0 --adam 300 --lbfgs 6000

# the other models: add one option
#   B1: --pde-weight 0      M2: --adaptive      M2mean: --adaptive --adapt-stat mean
#   M3: --q-model isotherm  train on DG data instead of the workbook: --train-data dg
#   quick smoke test (about 1 minute; checks that the code runs, the errors are not meaningful): --quick

python m1/b2_gp.py --comp 1    # Gaussian-process baseline
python m1/b2_gp.py --comp 2
```

One PINN run takes 25–130 minutes on 8 CPU cores.

### 5.4 All experiments on a Slurm cluster

`darwin/jobs_round1.txt` (48 runs) and `darwin/jobs_round2.txt` (20 runs) list the options of every reported run,
one per line; `darwin/run_round*.slurm` runs line `$SLURM_ARRAY_TASK_ID` with 8 cores per task.
Edit the paths in `darwin/env.sh` for your system, then:

```bash
mkdir -p logs
sbatch darwin/run_round1.slurm
sbatch darwin/run_round2.slurm
```

### 5.5 Tables and figures

```bash
python m1/summarize.py --results results/darwin --all-runs   # results/darwin/summary.md and .csv
python plots/presentation_figs.py                            # figures/presentation/ (needs predictions.npz)
```

### 5.6 Real-data study (measured chromatograms)

```bash
python real/real_pinn.py --enant 2 --model m3 --fit-D --quick   # smoke test, 1–2 minutes
python real/ed_baseline.py                                     # ED model with the measured isotherm (~10 s)
sbatch darwin/run_real.slurm                                   # 70 PINN runs: 2 enantiomers x 7 models x 5 seeds
python real/summarize_real.py                                  # results/real/summary.md
python real/real_figs.py                                       # figures/real/figR1-R3
```

Without a cluster: `powershell -ExecutionPolicy Bypass -File real\run_laptop.ps1 -Seeds 1` (seed 0 only).
The data are built from the authors' released measurements and from digitised figures of the paper
(validated to 0.6 % against the released data): `python real/build_real_data.py`.

## 6. Limitations and known issues

- **Real data:** the enantiomer-1 curves and both measured isotherms are digitised from the paper's figures
  (validated to 0.6 % on a run where the original data are available); the measured static isotherm does not
  reproduce the elution curves exactly with the ED model, so it is an independent reference, not an exact truth.
  Nothing is measured inside the real column, so interior (field) errors can only be assessed in simulation.
- **Single components only.** The binary (two-component) case was not run with M3.
- **One held-out experiment per component**, as in the paper.
- **No like-for-like comparison with the paper's 0.04.** The paper's reference is not published; comparing against
  a ~200-cell finite-volume reference would be the fair test.
- **M3, component 1, workbook data:** the outlet front arrives a few seconds early, giving a larger outlet error
  (0.077 vs the workbook); trained on DG data this disappears (0.015 vs DG), so it reflects the smoothed data.
- **M2:** two component-2 runs reached the 3-hour limit in round 1 and were rerun with 6 hours (round 2).
- **Run logs:** the Slurm scripts write to `logs/`, which must exist before `sbatch` (`mkdir -p logs`); in our runs
  it did not, so per-run training logs were not kept. Each run's `history.json` holds its full loss history.
- **Seeds are not portable across PyTorch versions:** the same seed gave a component-2 M1 field error of 0.57 on the
  laptop and 0.28 on DARWIN. This is another symptom of M1's ill-posedness; M3 is stable across seeds.
- **Isotherm parameter H₂:** the paper lists H = 2; the data are consistent with H ≈ 1.19, which we use.
- **Exploratory notebook** (`chromatography_pinn.ipynb`): a binary PINN on synthetic data from a finite-volume
  generator (`data/synthetic/`). Its data-loading cells were fixed, but the generator uses the isotherm form
  H_i b_i c_i / (1 + b₁c₁ + b₂c₂), 80 cells, a Danckwerts inlet and 800 s, which differ from the paper's setup; it
  is not used for the reported results.

## 7. Use of AI tools

Code, analysis, figures and documentation were developed with the help of Claude (Anthropic), used as a
programming and writing assistant. All experiments were run, checked and interpreted by the team.

## References

- Subraveti, Li, Prasad, Rajendran, "Can a Computer 'Learn' Nonlinear Chromatography?" (PANACHE),
  *Ind. Eng. Chem. Res.* 62 (2023) 5929–5944. Training workbook: the paper's public Supporting Information;
  authors' code: ChromPANACHE (GPL-3.0).
- S. Wang, Y. Teng, P. Perdikaris, "Understanding and mitigating gradient flow pathologies in physics-informed
  neural networks", *SIAM J. Sci. Comput.* 43 (2021) A3055–A3081.
- J. S. Hesthaven, T. Warburton, *Nodal Discontinuous Galerkin Methods*, Springer, 2008.
- X. Zhang, C.-W. Shu, "On maximum-principle-satisfying high order schemes for scalar conservation laws",
  *J. Comput. Phys.* 229 (2010) 3091–3120.
