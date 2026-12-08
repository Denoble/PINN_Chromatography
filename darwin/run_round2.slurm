#!/bin/bash
#SBATCH --job-name=pinn_r2
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=1-20
#SBATCH --output=/lustre/tensor_pde/pinn_chrom/logs/%x-%A_%a.out

source /lustre/tensor_pde/pinn_chrom/PINN_Chromatography/darwin/env.sh
cd $PINN_ROOT/PINN_Chromatography
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" darwin/jobs_round2.txt)
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $ARGS"
$PY m1/panache_pinn.py --adam 300 --lbfgs 6000 --log-every 200 $ARGS
