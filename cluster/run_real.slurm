#!/bin/bash
# Real-data PINN runs, one per array task: lines 1-70 = 2 enantiomers x 7 models x 5 seeds,
# lines 71-80 = monotone PINN with the published dispersion (2 enantiomers x 5 seeds).
# Each task: 8 cores; expected 10-30 min, a few up to about 1 h.
#SBATCH --job-name=pinn_real
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=1-80
#SBATCH --output=/lustre/tensor_pde/pinn_chrom/logs/%x-%A_%a.out

source /lustre/tensor_pde/pinn_chrom/PINN_Chromatography/cluster/env.sh
cd $PINN_ROOT/PINN_Chromatography
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" cluster/jobs_real.txt)
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $ARGS"
$PY 5_real_data_study/real_pinn.py $ARGS
