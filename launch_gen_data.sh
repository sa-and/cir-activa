#!/bin/sh
#SBATCH --time=13:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
##SBATCH -C cpunode
##SBATCH -p defq
##SBATCH --gres=gpu:1
# Load GPU drivers
#module load cuDNN/cuda12.6/9.8.0.87 cuda12.6/toolkit/12.6
# module load cuDNN/cuda10.1
# This loads the anaconda virtual environment with our packages
source /home/asr448/.bashrc
conda activate TS
python3 generate_data.py
