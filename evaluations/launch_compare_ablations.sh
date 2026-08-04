#!/bin/sh
#SBATCH --time=01:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -C gpunode
##SBATCH -p fatq
#SBATCH --gres=gpu:1
#SBATCH --output=/home/asr448/TS_effect_estimation/evaluations/compare_ablations_%j.out
#SBATCH --error=/home/asr448/TS_effect_estimation/evaluations/compare_ablations_%j.err

module load cuDNN/cuda12.6/9.8.0.87 cuda12.6/toolkit/12.6
source /home/asr448/.bashrc
conda activate TS

cd /home/asr448/TS_effect_estimation
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# Two-axis ablation (expressiveness x bucketed-time decoder), see ablation_design.
# All four cells of the grid are evaluated here, on the cyclical-mean data.
# Each checkpoint's axis settings were verified from its saved config
# (use_flow_prior/latent_per_var for expressiveness, use_bucket_decoder for
# the decoder axis), since these are scratch save paths rather than the
# launch_ablation.sh job-name convention.
DATA=./data/generated/cyclical025_mean_5000_5perscm_5inttraj_subsampled_test.joblib
EXPR_BUCKET_MODEL=./models/delme55_best.pkl    # expressive=True,  bucket=True  (full)
EXPR_GMMDEC_MODEL=./models/delme57_best.pkl    # expressive=True,  bucket=False
BASE_BUCKET_MODEL=./models/delme59_best.pkl    # expressive=False, bucket=True
BASE_GMMDEC_MODEL=./models/delme61_best.pkl    # expressive=False, bucket=False (base)

echo "=== Evaluating expressive + bucket decoder (full) ==="
python3 evaluations/eval_ours.py \
    --model-path "$EXPR_BUCKET_MODEL" \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_expr_bucket.json \
    --n-batches 50 --batch-size 64 --samples-from-prior 10 --ate-samples 50

echo ""
echo "=== Evaluating expressive + GMM decoder ==="
python3 evaluations/eval_ours.py \
    --model-path "$EXPR_GMMDEC_MODEL" \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_expr_gmmdec.json \
    --n-batches 50 --batch-size 64 --samples-from-prior 10 --ate-samples 50

echo ""
echo "=== Evaluating GMM prior baseline + bucket decoder ==="
python3 evaluations/eval_ours.py \
    --model-path "$BASE_BUCKET_MODEL" \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_base_bucket.json \
    --n-batches 50 --batch-size 64 --samples-from-prior 10 --ate-samples 50

echo ""
echo "=== Evaluating GMM prior baseline + GMM decoder (base, both-inactive) ==="
python3 evaluations/eval_ours.py \
    --model-path "$BASE_GMMDEC_MODEL" \
    --test-data-path "$DATA" \
    --output-path ./evaluations/results_base_gmmdec.json \
    --n-batches 50 --batch-size 64 --samples-from-prior 10 --ate-samples 50

echo ""
echo "=== Ablation comparison ==="
python3 evaluations/print_comparison.py \
    --result-files \
        evaluations/results_expr_bucket.json \
        evaluations/results_expr_gmmdec.json \
        evaluations/results_base_bucket.json \
        evaluations/results_base_gmmdec.json \
    --labels "Expressive+Bucket" "Expressive+GMMdec" "Baseline+Bucket" "Base (both-off)"
