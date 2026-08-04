#!/bin/bash
#SBATCH --time=13:00:00
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=4
#SBATCH -C A4000
##SBATCH -p fatq
#SBATCH --gres=gpu:4
#SBATCH --output=/home/asr448/TS_effect_estimation/ablation_%x_%j.out
#SBATCH --error=/home/asr448/TS_effect_estimation/ablation_%x_%j.err

# Two-axis ablation (see ablation_design): expressiveness x bucketed-time decoder.
# These are tyro boolean SWITCHES (no True/False value) — use --flag / --no-flag.
# Usage (cross expressiveness x bucketed-time decoder). The job name becomes the
# checkpoint name:
#   sbatch -J expr_bucket    launch_ablation.sh --expressive-model    --use-bucket-decoder
#   sbatch -J expr_gmmdec    launch_ablation.sh --expressive-model    --no-use-bucket-decoder
#   sbatch -J base_bucket    launch_ablation.sh --no-expressive-model --use-bucket-decoder
#   sbatch -J base_gmmdec    launch_ablation.sh --no-expressive-model --no-use-bucket-decoder

# Load GPU drivers. nvhpc-byo-compiler ships NCCL for CUDA 12.6 and does NOT
# override the loaded cuda12.6 toolkit ("byo" = bring-your-own compiler/CUDA).
module load cuDNN/cuda12.6/9.8.0.87 cuda12.6/toolkit/12.6 nvhpc-byo-compiler/24.11
source /home/asr448/.bashrc
conda activate TS

cd /home/asr448/TS_effect_estimation
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Multi-host JAX bootstrap (matches launch.sh): the first node in the allocation
# acts as coordinator; all srun tasks attach via JAX_COORDINATOR_ADDR. train.py
# skips jax.distributed.initialize automatically when SLURM_NTASKS == 1.
export JAX_COORDINATOR_ADDR="$(scontrol show hostnames $SLURM_NODELIST | head -n1):12345"
export PYTHONUNBUFFERED=1

JOB_NAME="${SLURM_JOB_NAME:-ablate}"
SAVE_PATH="./models/${JOB_NAME}.pkl"

# Normalize the two ablation booleans so BOTH spellings work:
#   --expressive_model True   /  --expressive-model        -> --expressive-model
#   --expressive_model False  /  --no-expressive-model     -> --no-expressive-model
# (tyro wants switches, not "True/False" values; this translates the value form.)
ARGS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --expressive_model|--expressive-model)
            if [ "$2" = "True" ] || [ "$2" = "true" ]; then ARGS+=(--expressive-model); shift 2
            elif [ "$2" = "False" ] || [ "$2" = "false" ]; then ARGS+=(--no-expressive-model); shift 2
            else ARGS+=(--expressive-model); shift; fi ;;
        --no-expressive_model|--no-expressive-model)
            ARGS+=(--no-expressive-model); shift ;;
        --use_bucket_decoder|--use-bucket-decoder)
            if [ "$2" = "True" ] || [ "$2" = "true" ]; then ARGS+=(--use-bucket-decoder); shift 2
            elif [ "$2" = "False" ] || [ "$2" = "false" ]; then ARGS+=(--no-use-bucket-decoder); shift 2
            else ARGS+=(--use-bucket-decoder); shift; fi ;;
        --no-use_bucket_decoder|--no-use-bucket-decoder)
            ARGS+=(--no-use-bucket-decoder); shift ;;
        *)
            ARGS+=("$1"); shift ;;
    esac
done

# One Python process per task; srun assigns SLURM_PROCID / SLURM_NTASKS /
# SLURM_LOCALID, which train.py's bootstrap reads to pick each process's GPU.
srun --kill-on-bad-exit=1 python3 -u train.py \
    --save_path "$SAVE_PATH" \
    --track \
    "${ARGS[@]}"
