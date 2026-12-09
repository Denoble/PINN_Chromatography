# 5. Real-data study: PINNs on measured chromatograms

**Code, data preparation, runs and analysis: Gitansh Dandona.** A reproducible re-run and extension of Rajesh
Shukla's real-data exploration (`2_real_data_exploration/`), with an independent implementation, five seeds per
model, a classical baseline and the constrained model M3 from the simulation study (`4_simulation_study/`).

Does the simulation finding hold on real measurements? Same PINN formulation, loss and optimiser as
`4_simulation_study/panache_pinn.py`, trained on measured overload-elution chromatograms of Tröger's base enantiomers
(data and sources: `data/real/README.md`). Each model learns from three runs and predicts the paper's
held-out run (OE3 for enantiomer 1, OE7 for enantiomer 2).

| Tag | Model | Question |
|---|---|---|
| ED-published, ED-fitted | ED model with the **measured** isotherm, published or fitted D (no network) | Classical "measure the isotherm, then simulate" baseline |
| B1 | Same network, no physics | Is physics needed? |
| M1, M1D | PANACHE: q\* a free output (published / fitted D) | Does the paper reproduce? Is its q\* a real isotherm? |
| LANGD | q\* = Hc/(1+bc), H, b, D learned | Does assuming a formula help? |
| MONO, MONOD | q\* increasing in c, learned by a small network (published / fitted D) | A shape constraint without a formula |
| M3, M3D | **Ours:** q\* = c·f(c), f > 0 a small network (published / fitted D) | Does our fix work on real data? |

Metrics (all against measurements): outlet relative L2 error of the held-out run; learned isotherm
vs the independently measured isotherm points (relative L2, share within 10 %); isotherm *spread*
(0 when q\* is a single curve of c, large when one c has many q\* values: the free-q\* loophole);
dispersion D and the plate number N = uL/(2D) it implies.

| File | Purpose |
|---|---|
| `realdata.py` | Data loading, scaling, metrics (NumPy only) |
| `real_pinn.py` | Train and evaluate one PINN |
| `ed_baseline.py` | ED-model baseline with the measured isotherm (about 10 s) |
| `summarize_real.py` | `5_real_data_study/results/summary.md` and `.csv`, mean ± SD over seeds |
| `real_figs.py` | `5_real_data_study/figures/figR1–R3` and `table_real.md` from the saved results |
| `compare_with_exploration.py` | Side-by-side with `2_real_data_exploration/` on the same data: table, verdict (agree / which is better), `figures/figR4_comparison.png` |
| `build_real_data.py`, `digitise/` | How `data/real/` was made |
| `run_laptop.ps1` | Run everything on a Windows laptop |

Run (from the repository root):
```bash
python 5_real_data_study/real_pinn.py --enant 2 --model m3 --fit-D --quick     # smoke test, 1–2 minutes
python 5_real_data_study/ed_baseline.py                                       # baselines
sbatch cluster/run_real.slurm                                     # all 80 PINN runs on DARWIN
python 5_real_data_study/summarize_real.py && python 5_real_data_study/real_figs.py        # table and figures
```
