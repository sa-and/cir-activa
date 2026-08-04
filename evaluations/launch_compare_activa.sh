#!/bin/sh
#SBATCH --time=02:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -C gpunode
##SBATCH -p fatq
#SBATCH --gres=gpu:1
#SBATCH --output=/home/asr448/TS_effect_estimation/evaluations/compare_activa_%j.out
#SBATCH --error=/home/asr448/TS_effect_estimation/evaluations/compare_activa_%j.err

source /home/asr448/.bashrc
cd /home/asr448/TS_effect_estimation
export XLA_PYTHON_CLIENT_PREALLOCATE=false

DATA=./data/generated/noncyclical025_mean_5000_5perscm_5inttraj_subsampled_test.joblib
OUR_MODEL=./models/delme56_best.pkl
ACTIVA_MODEL=/home/asr448/TS_effect_estimation/models/ACTIVA/noncyclical025_mean_5000_5perscm_5inttraj_subsampled_best
MACE_TNP_MODEL=/home/asr448/TS_effect_estimation//models/MACE_TNP/noncyclical025_cir_5perscm_5inttraj_subsampled_best.pt

echo "=== Evaluating our SimpleCVAE (TS env, cuda12.6) ==="
module load cuDNN/cuda12.6/9.8.0.87 cuda12.6/toolkit/12.6
conda activate TS
python3 evaluations/eval_ours.py \
    --model-path "$OUR_MODEL" \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_ours.json \
    --n-batches 60 --batch-size 64 --samples-from-prior 100 --ate-samples 50

echo ""
echo "=== Evaluating ACTIVA (amort env, cuda12.3) ==="
module unload cuDNN/cuda12.6/9.8.0.87 cuda12.6/toolkit/12.6
module load cuda12.3/toolkit/12.3 cuDNN/cuda12.3/9.4.0.58
conda activate amort
python3 evaluations/eval_activa.py \
    --model-path "$ACTIVA_MODEL" \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_activa.json \
    --n-batches 60 --batch-size 64 --samples-from-prior 100 --ate-samples 50

echo ""
echo "=== Evaluating MACE-TNP (mace_tnp env, cuda12.3) ==="
export CONDA_ENVS_PATH=/var/scratch/asr448/conda/envs
conda activate mace_tnp
python3 evaluations/eval_mace_tnp.py \
    --model-path "$MACE_TNP_MODEL" \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_mace_tnp.json \
    --n-batches 60 --batch-size 64 --ate-samples 50

echo ""
echo "=== Oracle baseline (TS env, CPU is fine) ==="
conda activate TS
python3 evaluations/eval_oracle.py \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_oracle.json \
    --n-batches 60 --batch-size 64

echo ""
echo "=== GMM conditioning baseline (TS env, CPU) ==="
conda activate TS
python3 evaluations/eval_gmm_baseline.py \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_gmm_baseline.json \
    --n-components 8 --n-batches 60 --batch-size 64 --ate-samples 50

echo ""
echo "=== Comparison ==="
python3 evaluations/print_comparison.py \
    --result-files evaluations/results_ours.json evaluations/results_activa.json evaluations/results_mace_tnp.json evaluations/results_oracle.json evaluations/results_gmm_baseline.json \
    --labels "Our SimpleCVAE" ACTIVA MACE-TNP Oracle GMM-cond
