#!/bin/bash
#SBATCH --job-name=pinn_r1
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=1-48
#SBATCH --output=/lustre/tensor_pde/pinn_chrom/logs/%x-%A_%a.out

source /lustre/tensor_pde/pinn_chrom/PINN_Chromatography/cluster/env.sh
cd $PINN_ROOT/PINN_Chromatography
ARGS=$(sed -n "${SLURM_ARRAY_TASK_ID}p" cluster/jobs_round1.txt)
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $ARGS"
$PY 4_simulation_study/panache_pinn.py --adam 300 --lbfgs 6000 --log-every 200 $ARGS
