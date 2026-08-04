# CIR-ACTIVA

Code for **"Amortized Interventional Forecasting for Multivariate CIR Processes."**

The model answers interventional queries about multivariate Cox–Ingersoll–Ross (CIR)
processes — given an observational context and an intervention on one variable, predict
the *distribution* of the post-intervention trajectory — amortized across structural
causal models, so no per-instance refitting is needed at query time.

This README follows the pipeline in order: calibrate → generate → train → evaluate → plot.

---

## Setup

Everything in this repository runs in a single environment (Python 3.12, JAX on CUDA 12):

```bash
conda create -n TS python=3.12
conda activate TS
pip install -r requirements.txt
```

`requirements.txt` pins the versions the paper's results were produced with. On a CPU-only
machine, swap the `jax[cuda12]` line for plain `jax` — everything runs, just slowly.

Check the install:

```bash
python3 -c "import jax; print(jax.__version__, jax.devices())"
```

On a cluster the CUDA runtime comes from modules rather than pip, and the `launch_*.sh`
scripts load them before activating the environment, e.g.

```bash
module load cuDNN/cuda12.6/9.8.0.87 cuda12.6/toolkit/12.6 nvhpc-byo-compiler/24.11
```

Training logs to Weights & Biases, so run `wandb login` once (or set `WANDB_MODE=offline`).

**Baseline environments.** The two learned baselines are PyTorch code from a separate
repository and need their own environments, named `amort` (ACTIVA) and `mace_tnp`
(MACE-TNP) in the launch scripts — see [Baselines](#4-baselines). Nothing in
`requirements.txt` is needed for them, and they are not needed for anything else.

All long-running steps are SLURM jobs; each `launch_*.sh` wraps the corresponding Python
entry point with the right allocation and module loads. Paths inside them are absolute and
point at `/home/asr448/TS_effect_estimation` — adjust before running elsewhere.

---

## 1. Calibration

`fit_cir_new.py` calibrates CIR parameters `(κ, b, σ)` on the CDS panel by maximum
likelihood from the exact noncentral chi-square one-step transition density (Poisson-mixture
form, in JAX with float64), then fits a Gaussian mixture over
`ψ = (log κ, log b, log σ, log x⁰)` by EM.

```bash
python3 fit_cir_new.py     # reads cds_public.csv
```

The corpus is `cds_public.csv` (661 single-name 5Y CDS series, daily, 2015--2021). It is
not tracked in this repository and has to be supplied separately; the fitted mixture is
already baked into `generate_data.py`, so data generation works without it.

It **prints** the fitted mixture rather than serializing it. Those numbers are pasted by
hand into `generate_data.py` as `CIR_WEIGHTS` / `CIR_MEANS` / `CIR_COVARIANCE`
(`generate_data.py:218`). The active fit is the 3-component mixture; earlier 2-, 4- and
5-component fits are kept commented out above it. **Re-running calibration does not change
generation until you copy the new numbers across.**

## 2. Data generation

```bash
sbatch launch_gen_data.sh      # or: python3 generate_data.py
```

`generate_data.py` has no CLI — configuration is the `DEFAULT_*` constants at the top of the
file. The committed values are the ones used for the paper:

| Constant | Value | Paper |
|---|---|---|
| `DEFAULT_N_NODES` | 3 | variables *d* |
| `DEFAULT_EDGE_PROBABILITY` | 0.5 | edge probability |
| `DEFAULT_CONFOUNDING` | `True` | shared exogenous noise |
| `DEFAULT_WARMUP` | 100 | discarded warm-up steps |
| `DEFAULT_OBS_POOL` / `DEFAULT_N_OBS_SAMPLES` | 200 / 50 | *T*obs / *S*obs |
| `DEFAULT_INT_POOL` / `DEFAULT_N_INT_SAMPLES` | 100 / 30 | *T*int / *S*int |
| `DEFAULT_N_INT_TRAJECTORIES` | 5 | *K*int |
| `DEFAULT_N_RUNS_PER_SCM` | 5 | datasets per SCM |
| `DEFAULT_N_DATASETS` | 5000 | corpus size |
| `VALUE_RANGE_MIN/MAX` | −0.1 / 10 | divergence discard threshold |
| train/val/test | 0.70 / 0.15 / 0.15 | instance-level split |

The intervention is soft and multiplicative, `δ ~ N(0.20, 0.05²)` drawn once per dataset
(`generate_data.py:971`).

**Time-modulation variant** is the single switch `DEFAULT_CYCLICAL`:

- `False` → non-cyclical, `c_i(t) = 1`
- `True` → cyclical, `c_i(t) = 1 + A_i sin(ω_i t + φ_i)` with `A ~ U(0.2, 0.5)` and
  `n_cyc ~ U(0, 3)` cycles over the interventional window (`CYCLICAL_AMP_RANGE`,
  `CYCLICAL_NCYC_RANGE`)

The paper evaluates both, so generate twice, flipping the switch and `DEFAULT_SAVE_FILE`.
Each run writes `<name>_train/_val/_test.joblib`.

**Format.** A `.joblib` is a list of `(dm, x, graph, iv)` tuples: `dm` is the observational
context `(S_obs, d+1)`, `x` the stacked interventional trajectories `(K·S_int, d+1)`, and the
last column of each is **time** — time is a variable of the model throughout. `iv` holds `δ`
at the intervened index and 0 elsewhere.

## 3. Model and training

`models.py` contains a single model, `SimpleCVAE` (CIR-ACTIVA):

| Piece | Class |
|---|---|
| Encoder (two towers, obs + interventional) | `EquivariantNPTEncoder` |
| Posterior over the `(V, L)` latent | `MVNDiagPerVarNetwork` |
| Prior — conditional normalizing flow | `ConditionalCNF` + `EquivariantVelocityField` |
| Prior — diagonal GMM (ablation baseline) | `ConditionalDiagGMM` |
| Decoder — horizon-bucketed joint | `SimpleTransformerBucketDecoder` → `BucketedJointGaussianUniform` |
| Decoder — plain GMM over `(X, t)` | `SimpleTransformerDecoder` → `JointGaussianMixture` |

Both output likelihoods live in `distributions.py`. Everything is permutation-equivariant
over variables and invariant over context samples.

```bash
sbatch launch.sh
```

`train.py` maximizes the β-CVAE objective with the KL normalized per time step, a free-bits
floor, and a sigmoid β warm-up; model selection keeps the checkpoint with the lowest
prior-path predictive NLL on validation (`<save_path>_best.pkl`). Arguments are `tyro`-parsed
and **default to the paper's hyperparameters** — hidden width 128, embedding 28, 4 heads,
4 encoder / 4 decoder layers, dropout 0.1, `L = 8` latent channels, `K = 8` buckets, 2-layer
flow with 8 ODE steps, β = 25 with a 0.5-nat free-bits floor, lr 1e-3, 5000 epochs, batch 128,
warm-up 4500 epochs, posterior-std ceiling 3.0, flow-velocity ceiling 5.0, bfloat16.

Set the data and output paths, which are per-run:

```bash
python3 train.py \
  --train_data_path ./data/generated/<name>_train.joblib \
  --val_data_path   ./data/generated/<name>_val.joblib \
  --save_path       ./models/<run>.pkl
```

**Ablation grid.** Two boolean switches cross into the four reported variants.
`launch_ablation.sh` normalizes both flag spellings and names the checkpoint after the job:

```bash
sbatch -J expr_bucket launch_ablation.sh --expressive-model    --use-bucket-decoder   # Full
sbatch -J expr_gmmdec launch_ablation.sh --expressive-model    --no-use-bucket-decoder # −bucket
sbatch -J base_bucket launch_ablation.sh --no-expressive-model --use-bucket-decoder    # −expr
sbatch -J base_gmmdec launch_ablation.sh --no-expressive-model --no-use-bucket-decoder # base
```

## 4. Baselines

| Baseline | Train | Evaluate |
|---|---|---|
| **ACTIVA** | `launch_convert_activa_data.sh` → `launch_activa_train_5perscm.sh` | `eval_activa.py` |
| **MACE-TNP** | `launch_convert_mace_tnp_data.sh` → `launch_mace_tnp_train.sh` (`train_mace_tnp_cir.py`) | `eval_mace_tnp.py` |
| **GMR** (non-causal, K = 8) | — fit per instance at eval time | `eval_gmm_baseline.py` |
| **Oracle** (leave-one-out floor) | — | `eval_oracle.py` |

ACTIVA and MACE-TNP live in a **separate external repository**, hardcoded as
`activa_repo_path` / `mace_tnp_repo_path` in the two eval scripts
(`/home/asr448/Amortized_Interventional_Distribution_Estimation`); ACTIVA also trains under
its own conda env (`amort`). `train_mace_tnp_cir.py` wraps MACE-TNP's training loop to fix a
train/inference query-token mismatch in the upstream repo — see its docstring.

## 5. Evaluation and figures

All estimators share the scoring harness in `evaluations/eval_common.py`: sample-based
Energy, Variogram and CRPS, lower is better. Scores are reported both as the whole-horizon
**joint** (decomposed into all / descendants / non-descendants of the intervened variable)
and as the **exact-time conditional** `p(Y | t)`, aggregated into 5 equal-width horizon bins.

```bash
sbatch evaluations/launch_compare_activa.sh      # ours vs ACTIVA, MACE-TNP, GMR, Oracle
sbatch evaluations/launch_compare_ablations.sh   # the four ablation cells
```

Each eval writes a `results_*.json` **and** prints a comparison table to its SLURM `.out` log.
The two figure/table producers read those `.out` logs:

| Output | Script |
|---|---|
| `causal_role_dumbbell.pdf`, `horizon_skill_grid.pdf` (the paper's two figures) | `plot_paper_figs.py` |
| Ablation table numbers | `print_comparison.py` |
| Horizon-resolved ablation figure (not in the paper) | `plot_ablation.py` |

```bash
python3 evaluations/plot_paper_figs.py \
    evaluations/eval_<run>_best.out:non-cyclical \
    evaluations/eval_<run>_cycl_best.out:cyclical \
    --outdir evaluations
```
