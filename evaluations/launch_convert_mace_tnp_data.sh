#!/bin/sh
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -C A6000
#SBATCH -p fatq
#SBATCH --gres=gpu:1
#SBATCH --output=/home/asr448/TS_effect_estimation/evaluations/convert_mace_tnp_data_%j.out
#SBATCH --error=/home/asr448/TS_effect_estimation/evaluations/convert_mace_tnp_data_%j.err

source /home/asr448/.bashrc
cd /home/asr448/TS_effect_estimation

export CONDA_ENVS_PATH=/var/scratch/asr448/conda/envs
export JAX_PLATFORMS=cpu
conda activate mace_tnp

DATA_BASE=./data/generated/noncyclical025_mean_5000_5perscm_5inttraj_subsampled
OUT_DIR=./data/MACE/noncyclical025_cir_5perscm_5inttraj_subsampled

mkdir -p "$OUT_DIR"

echo "Converting cir_5perscm_5inttraj splits to MACE-TNP HDF5 format ..."
python3 evaluations/convert_data_for_mace_tnp.py \
    --train-path "${DATA_BASE}_train.joblib" \
    --val-path   "${DATA_BASE}_val.joblib" \
    --test-path  "${DATA_BASE}_test.joblib" \
    --output-dir "$OUT_DIR"

echo "Done."
