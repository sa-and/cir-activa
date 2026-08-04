#!/bin/sh
#SBATCH --time=24:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -C A6000
#SBATCH -p fatq
#SBATCH --gres=gpu:1
#SBATCH --output=/home/asr448/TS_effect_estimation/evaluations/mace_tnp_train_%j.out
#SBATCH --error=/home/asr448/TS_effect_estimation/evaluations/mace_tnp_train_%j.err

source /home/asr448/.bashrc
module load cuda12.3/toolkit/12.3 cuDNN/cuda12.3/9.4.0.58

export CONDA_ENVS_PATH=/var/scratch/asr448/conda/envs
export TMPDIR=/var/scratch/asr448
export PIP_CACHE_DIR=/var/scratch/asr448/pip-cache

conda activate mace_tnp

TS_DIR=/home/asr448/TS_effect_estimation
ACTIVA_DIR=/home/asr448/Amortized_Interventional_Distribution_Estimation
DATA_DIR=${TS_DIR}/data/MACE/noncyclical025_cir_5perscm_5inttraj_subsampled
SAVE_PATH=${TS_DIR}/models/MACE_TNP/noncyclical025_cir_5perscm_5inttraj_subsampled.pt

# Data conversion is a separate prerequisite step. Run manually before submitting:
#   conda activate mace_tnp
#   python ${TS_DIR}/evaluations/convert_data_for_mace_tnp.py \
#       --train-path ${TS_DIR}/full025chuncks_mean_1000_3perscm_train.joblib \
#       --val-path   ${TS_DIR}/full025chuncks_mean_1000_3perscm_val.joblib \
#       --test-path  ${TS_DIR}/full025chuncks_mean_1000_3perscm_test.joblib \
#       --output-dir ${DATA_DIR}

mkdir -p $(dirname ${SAVE_PATH})

srun python ${TS_DIR}/evaluations/train_mace_tnp_cir.py \
    --data-dir     ${DATA_DIR} \
    --save-path    ${SAVE_PATH} \
    --amortized-repo ${ACTIVA_DIR} \
    --epochs 5000 \
    --batch-size 64 \
    --n-vars 4 \
    --d-model 128 \
    --num-heads 4 \
    --num-encoder-layers 4 \
    --num-mixture-components 8 \
    --track

echo "MACE-TNP training complete. Checkpoint: ${SAVE_PATH}"
