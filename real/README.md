# Real-data study: PINNs on measured chromatograms

Does the simulation finding hold on real measurements? Same PINN formulation, loss and optimiser as
`m1/panache_pinn.py`, trained on measured overload-elution chromatograms of Tröger's base enantiomers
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
| `summarize_real.py` | `results/real/summary.md` and `.csv`, mean ± SD over seeds |
| `real_figs.py` | `figures/real/figR1–R3` and `table_real.md` from the saved results |
| `build_real_data.py`, `digitise/` | How `data/real/` was made |
| `run_laptop.ps1` | Run everything on a Windows laptop |

Run (from the repository root):
```bash
python real/real_pinn.py --enant 2 --model m3 --fit-D --quick     # smoke test, 1–2 minutes
python real/ed_baseline.py                                       # baselines
sbatch darwin/run_real.slurm                                     # all 80 PINN runs on DARWIN
python real/summarize_real.py && python real/real_figs.py        # table and figures
```
