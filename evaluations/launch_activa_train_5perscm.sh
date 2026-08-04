#!/bin/sh
#SBATCH --time=12:00:00
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -C A6000
#SBATCH -p fatq
#SBATCH --gres=gpu:1
#SBATCH --output=/home/asr448/TS_effect_estimation/evaluations/activa_train_5perscm_%j.out
#SBATCH --error=/home/asr448/TS_effect_estimation/evaluations/activa_train_5perscm_%j.err

source /home/asr448/.bashrc
cd /home/asr448/Amortized_Interventional_Distribution_Estimation
module load cuda12.3/toolkit/12.3 cuDNN/cuda12.3/9.4.0.58
export XLA_PYTHON_CLIENT_PREALLOCATE=false
conda activate amort

python3 train_vae.py \
    --data-path /home/asr448/TS_effect_estimation/data/ACTIVA/noncyclical025_mean_5000_5perscm_5inttraj_subsampled\
    --save-path /home/asr448/TS_effect_estimation/models/ACTIVA/noncyclical025_mean_5000_5perscm_5inttraj_subsampled\
    --epochs 5000 \
    --batch-size 128 \
    --learning-rate 3e-3 \
    --hidden-dim 128 \
    --embedding-dim 64 \
    --attention-heads 4 \
    --dropout 0.1 \
    --decoder-mixture-components 10 \
    --prior-mixture-components 8 \
    --n-prior-samples 1 \
    --n-kl-samples 1 \
    --kl-beta 50.0 \
    --track

echo "ACTIVA training complete."
