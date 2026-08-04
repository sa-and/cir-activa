#!/bin/sh
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -C A6000
#SBATCH -p fatq
#SBATCH --gres=gpu:1
#SBATCH --output=/home/asr448/TS_effect_estimation/evaluations/convert_activa_data_%j.out
#SBATCH --error=/home/asr448/TS_effect_estimation/evaluations/convert_activa_data_%j.err

source /home/asr448/.bashrc
cd /home/asr448/TS_effect_estimation
conda activate TS

DATA_BASE=./data/generated/cyclical025_mean_5000_5perscm_5inttraj_subsampled
OUT_BASE=./data/ACTIVA/cyclical025_mean_5000_5perscm_5inttraj_subsampled

mkdir -p ./data/ACTIVA

echo "Converting 5perscm_5inttraj splits to ACTIVA npz format ..."
python3 evaluations/convert_data_for_activa.py \
    --train-path "${DATA_BASE}_train.joblib" \
    --val-path   "${DATA_BASE}_val.joblib" \
    --test-path  "${DATA_BASE}_test.joblib" \
    --output-base "$OUT_BASE"

echo "Done."
