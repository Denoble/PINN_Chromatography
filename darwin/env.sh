# Environment for the PINN jobs on DARWIN (sourced by every job script)
export PINN_ROOT=/lustre/tensor_pde/pinn_chrom
export PY=$PINN_ROOT/env/bin/python
# use the environment's C++ runtime (DARWIN's system libstdc++ is too old for numpy)
export LD_LIBRARY_PATH=$PINN_ROOT/env/lib:$LD_LIBRARY_PATH
# one thread per core that Slurm gives the job
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
