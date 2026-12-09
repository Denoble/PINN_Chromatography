#!/bin/bash
#SBATCH --job-name=pinn_speed
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/lustre/tensor_pde/pinn_chrom/logs/%x-%j.out

source /lustre/tensor_pde/pinn_chrom/PINN_Chromatography/cluster/env.sh
cd $PINN_ROOT/PINN_Chromatography
echo "node: $(hostname)   cores allocated: $SLURM_CPUS_PER_TASK"
for th in 4 8 16; do
    export OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th OPENBLAS_NUM_THREADS=$th
    echo "===== $th threads ====="
    $PY 4_simulation_study/panache_pinn.py --comp 1 --adam 100 --lbfgs 0 --log-every 25 \
        --tag speed$th --out $PINN_ROOT/speedtest | grep -E "adam|Training time"
done
