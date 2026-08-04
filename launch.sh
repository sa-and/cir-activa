#!/bin/sh
#SBATCH --time=13:00:00
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=4
#SBATCH -C A4000
##SBATCH -p fatq
#SBATCH --gres=gpu:4

# Load GPU drivers. nvhpc-byo-compiler ships NCCL for CUDA 12.6 and does NOT
# override the loaded cuda12.6 toolkit ("byo" = bring-your-own compiler/CUDA).
module load cuDNN/cuda12.6/9.8.0.87 cuda12.6/toolkit/12.6 nvhpc-byo-compiler/24.11
source /home/asr448/.bashrc
conda activate TS

# Multi-host JAX bootstrap. The first node in the allocation acts as the
# coordinator; all srun tasks attach via JAX_COORDINATOR_ADDR. Single-node
# runs (nodes=1, ntasks=1) skip jax.distributed.initialize automatically.
export JAX_COORDINATOR_ADDR="$(scontrol show hostnames $SLURM_NODELIST | head -n1):12345"

# One Python process per task; srun assigns SLURM_PROCID / SLURM_NTASKS /
# SLURM_LOCALID. Each process picks its GPU via jax.distributed.initialize's
# local_device_ids=SLURM_LOCALID, so we don't touch CUDA_VISIBLE_DEVICES.
export PYTHONUNBUFFERED=1

# Decoder family switch. The train.py default is the bucketed decoder
# (use_bucket_decoder=True), so leave empty for bucketed time routing
# (BucketedJointGaussianUniform); uncomment the line below for the per-z
# Gaussian (GMM) decoder. Only the decoder/likelihood family changes.
DECODER_ARGS=""
# DECODER_ARGS="--no-use-bucket-decoder"

srun --kill-on-bad-exit=1 python3 -u train.py $DECODER_ARGS
