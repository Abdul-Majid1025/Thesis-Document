#!/bin/bash
#SBATCH --job-name=abaqus_gpu
#SBATCH --partition=pc-gpu-3060
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia_geforce_rtx_3060:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=09:00:00
#SBATCH --output=abaqus_gpu_%j.out
#SBATCH --error=abaqus_gpu_%j.err
module swap gnu15 intel
module load cuda
module load abaqus

export CUDA_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/25.9/cuda/13.0
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

export NSIGHT_HOME=/opt/nvidia/hpc_sdk/Linux_x86_64/25.9/compilers/bin
export PATH=$NSIGHT_HOME:$PATH

echo "========== HARDWARE CONFIGURATION =========="

echo "Compute node:"
hostname

echo "CPU information:"
lscpu | grep -E 'Model name|CPU\(s\)|Core\(s\) per socket|Socket\(s\)'

echo "Allocated CPUs:"
echo "Slurm CPUs: $SLURM_CPUS_PER_TASK"
echo "Available CPUs: $(nproc)"

echo "Memory:"
free -h

echo "GPU information:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "CUDA compiler:"
nvcc --version

echo "Slurm allocation:"
scontrol show job "$SLURM_JOB_ID"

echo "============================================="

abaqus job=ShearWaveSimulation_50X50X40Elements cpus=1 user=VUMAT.f90 double=both interactive
