#!/bin/bash
#SBATCH --job-name=abaqus_cpu
#SBATCH --partition=pc-gpu-3060
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=09:00:00
#SBATCH --output=abaqus_cpu_%j.out
#SBATCH --error=abaqus_cpu_%j.err

module swap gnu15 intel
module load abaqus

abaqus job=ShearWaveSimulation_50X50X40Elements cpus=1 user=VUMAT.f90 double=both interactive
