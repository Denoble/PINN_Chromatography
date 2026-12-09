# Cluster scripts (DARWIN, University of Delaware)

**Author: Gitansh Dandona.** Slurm job arrays used for every reported PINN run; each array task runs one line
of a job list with 8 CPU cores.

| File | Runs |
|---|---|
| `env.sh` | Python environment and thread settings (edit `PINN_ROOT` for your system) |
| `jobs_round1.txt`, `run_round1.slurm` | Simulation study, round 1: 48 runs (B1, M1, M2, M3, 5 seeds, workbook data) |
| `jobs_round2.txt`, `run_round2.slurm` | Simulation study, round 2: 20 runs (M1 and M3 on DG data, remaining M2 seeds) |
| `jobs_real.txt`, `run_real.slurm` | Real-data study: 80 runs (2 enantiomers × 8 models × 5 seeds) |
| `speedtest.slurm` | Timing test used to choose cores per task |

The log folder named in each script's `#SBATCH --output` line must exist (on DARWIN:
`/lustre/tensor_pde/pinn_chrom/logs`); change it and the path in `source .../cluster/env.sh` for your system.

```bash
sbatch cluster/run_round1.slurm
sbatch cluster/run_real.slurm                      # or one task: sbatch --array=71 cluster/run_real.slurm
```

Lesson from the real-data runs: tasks that shared a node with other heavy jobs ran up to 10× slower; those
tasks were rerun with `sbatch --exclusive` (same code and settings).
