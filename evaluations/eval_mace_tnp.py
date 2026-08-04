"""
Evaluate a trained MACE-TNP model and save results to a JSON file.

Matches the output schema of eval_ours.py / eval_activa.py so that
print_comparison.py can include MACE-TNP as a third column.

Key differences vs. eval_activa.py:
  - PyTorch model (not JAX/Flax).
  - The model predicts in z-score normalised space; NLL is Jacobian-corrected
    back to original space for fair comparison with the other models.
  - For central_coverage and ATE we reconstruct the GMM in original space and
    wrap it in a distrax distribution using the same eval_common helpers.

Usage:
  python eval_mace_tnp.py \\
    --model-path /home/asr448/TS_effect_estimation/models/MACE_TNP/cir_3perscm_best.pt \\
    --test-data-path ./full025chuncks_mean_1000_3perscm_test.joblib \\
    --output-path ./results_mace_tnp.json \\
    [--mace-tnp-repo-path ...] [--n-batches 50] [--batch-size 64] \\
    [--ate-samples 50] [--intervention-value 0.0] \\
    [--time-steps "110,125,145"] [--quantiles "0.5,0.8,0.9"]
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import joblib
import numpy as np
import torch
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal
import tyro

from eval_common import (
    compute_basic_metrics,
    compute_es_scale,
    compute_joint_coverage_from_dist,
    compute_ate_from_samples,
    compute_crps_from_samples,
    compute_energy_score_from_samples,
    compute_variogram_score_from_samples,
    compute_horizon_binned_metrics_from_samples,
    compute_tcond_metrics_from_gmm_np,
    print_tcond_summary,
    compute_split_nll_from_dist,
    compute_split_crps_from_samples,
    compute_split_energy_from_samples,
    compute_split_variogram_from_samples,
    compute_split_joint_coverage_from_dist,
    compute_split_ate_from_samples,
    ate_dict_to_json,
    parse_csv_floats,
    parse_horizon_bins,
)


@dataclass
class Args:
    model_path: str
    test_data_path: str
    output_path: str = "./results_mace_tnp.json"
    mace_tnp_repo_path: str = "/home/asr448/Amortized_Interventional_Distribution_Estimation"
    n_batches: int = 100_000  # default: evaluate full dataset
    batch_size: int = 512
    ate_samples: int = 50
    horizon_bins: str = "0,25,50,75,100"
    # Exact-time conditional metrics: bin edges and per-t conditional samples.
    tcond_bins: str = "0,20,40,60,80,100"
    tcond_samples: int = 50
    quantiles: str = "0.5,0.9,0.95"
    device: str = "cuda"


def _load_model(model_path: str, repo_path: str, device: torch.device):
    """Load a MACE-TNP checkpoint using evaluate_mace_tnp.load_model."""
    comparisons_dir = os.path.join(repo_path, "comparisons")
    if comparisons_dir not in sys.path:
        sys.path.insert(0, comparisons_dir)
    from evaluate_mace_tnp import load_model
    return load_model(model_path, device)


@torch.no_grad()
def _get_batch_gmm(
    model,
    dm_np: np.ndarray,
    x_np: np.ndarray,
    iv_np: np.ndarray,
    device: torch.device,
):
    """
    Run one forward pass and return GMM parameters plus z-score stats.

    Returns (all numpy):
        w_np:       (B, K)       — mixture weights
        means_orig: (B, K, D)   — component means in original space
        L_orig:     (B, K, D, D)— lower-triangular Cholesky in original space
        covs_orig:  (B, K, D, D)— full covariance matrices in original space
        nll_norm:   float        — NLL in z-score space (before Jacobian correction)
        log_std_sum: (B,)        — sum_d log(std_d) per sample, for Jacobian correction
    """
    B, n_obs, D = dm_np.shape
    obs = torch.tensor(dm_np, dtype=torch.float32, device=device)

    # Z-score normalisation matching train_mace_tnp.py collate_fn
    mean = obs.mean(dim=1, keepdim=True)    # (B, 1, D)
    std  = obs.std(dim=1,  keepdim=True) + 1e-8

    obs_norm = (obs - mean) / std

    # Intervention indices: argmax of |iv| over variable columns (exclude time)
    intvn_idx_np = np.argmax(np.abs(iv_np[:, :-1]), axis=1)   # (B,)
    intvn_idx = torch.tensor(intvn_idx_np, dtype=torch.long, device=device)

    # True intervention value per sample: empirical mean of the intervened
    # variable over the interventional time series (available in x_np).
    # iv stores the relative shift δ, not the absolute value, so we use x
    # directly rather than reconstructing from iv.
    intvn_vals_np = x_np[np.arange(B), :, intvn_idx_np].mean(axis=1)  # (B,)

    # Dummy target token: single token showing the (normalised) intervention
    # value at the intervened variable — same convention as model.predict()
    batch_idx = torch.arange(B, device=device)
    var_mean  = mean[batch_idx, 0, intvn_idx]   # (B,)
    var_std   = std[batch_idx,  0, intvn_idx]   # (B,)
    intvn_vals = torch.tensor(intvn_vals_np, dtype=torch.float32, device=device)
    dummy     = torch.zeros(B, 1, D, dtype=torch.float32, device=device)
    dummy[batch_idx, 0, intvn_idx] = (intvn_vals - var_mean) / var_std

    out = model(obs_norm, dummy, intvn_idx)

    weights = out.weights.float()   # (B, K)
    means   = out.means.float()     # (B, K, D)
    L_norm  = out.L.float()         # (B, K, D, D)

    # Transform GMM from z-score space to original space.
    # If x_norm ~ GMM(m_k, L_k L_k^T) and x_orig = x_norm * std + mean, then:
    #   m_orig_k = m_k * std + mean
    #   L_orig_k = diag(std) @ L_k   (scale rows of Cholesky by std)
    std_np  = std[:, 0, :].cpu().numpy()    # (B, D)
    mean_np = mean[:, 0, :].cpu().numpy()   # (B, D)
    w_np    = weights.cpu().numpy()         # (B, K)
    m_np    = means.cpu().numpy()           # (B, K, D)
    L_np    = L_norm.cpu().numpy()          # (B, K, D, D)

    L_orig    = L_np * std_np[:, None, :, None]         # (B, K, D, D)
    covs_orig = L_orig @ L_orig.transpose(0, 1, 3, 2)   # (B, K, D, D)
    means_orig = m_np * std_np[:, None, :] + mean_np[:, None, :]  # (B, K, D)

    log_std_sum = np.log(std_np).sum(axis=-1)   # (B,)

    return w_np, means_orig, L_orig, covs_orig, log_std_sum


def _compute_nll(
    w_np: np.ndarray,
    means_orig: np.ndarray,
    L_orig: np.ndarray,
    x_np: np.ndarray,
    log_std_sum: np.ndarray,
    device: torch.device,
) -> float:
    """
    Jacobian-corrected NLL in original space.

    log p_orig(x) = log p_norm(x_norm) - sum_d log(std_d)

    We evaluate log p_orig directly using the original-space GMM parameters
    (no need to normalise x; L_orig already encodes the scale).
    """
    w_t = torch.tensor(w_np,       dtype=torch.float32, device=device)
    m_t = torch.tensor(means_orig, dtype=torch.float32, device=device)
    L_t = torch.tensor(L_orig,     dtype=torch.float32, device=device)
    x_t = torch.tensor(x_np,       dtype=torch.float32, device=device)

    # Batch GMM: batch_shape=(B,), event_shape=(D,)
    mix  = Categorical(probs=w_t.unsqueeze(1))      # (B, 1, K)
    comp = MultivariateNormal(
        loc=m_t.unsqueeze(1),                        # (B, 1, K, D)
        scale_tril=L_t.unsqueeze(1),                 # (B, 1, K, D, D)
    )
    gmm = MixtureSameFamily(mix, comp)

    # x_t: (B, T, D) — log_prob broadcasts to (B, T)
    log_p_orig = gmm.log_prob(x_t)   # (B, T)
    # The Jacobian term (log|det J| = sum log std) is already baked into L_orig,
    # so log p_orig evaluated with L_orig is already in original scale.
    return float(-log_p_orig.mean().cpu())


def _draw_samples(
    w_np: np.ndarray,
    means_orig: np.ndarray,
    L_orig: np.ndarray,
    n_samples: int,
    device: torch.device,
) -> np.ndarray:
    """Draw n_samples from the original-space GMM. Returns (n_samples, B, D)."""
    w_t = torch.tensor(w_np,       dtype=torch.float32, device=device)
    m_t = torch.tensor(means_orig, dtype=torch.float32, device=device)
    L_t = torch.tensor(L_orig,     dtype=torch.float32, device=device)

    mix  = Categorical(probs=w_t)
    comp = MultivariateNormal(loc=m_t, scale_tril=L_t)
    gmm  = MixtureSameFamily(mix, comp)

    return gmm.sample((n_samples,)).cpu().numpy()  # (n_samples, B, D)


def main(args: Args) -> None:
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)

    print(f"Loading MACE-TNP from {args.model_path} ...", flush=True)
    model = _load_model(args.model_path, args.mace_tnp_repo_path, device)
    model.eval()

    print(f"Loading data from {args.test_data_path} ...", flush=True)
    raw = joblib.load(args.test_data_path)
    dm_all, x_all, graphs_all, iv_all = zip(*raw)
    dm_all     = np.array(dm_all,     dtype=np.float32)
    x_all      = np.array(x_all,      dtype=np.float32)
    iv_all     = np.array(iv_all,     dtype=np.float32)
    graphs_all = np.array(graphs_all, dtype=np.int32)
    N = dm_all.shape[0]
    print(f"  N={N}, shape {dm_all.shape}", flush=True)

    horizon_bins   = parse_horizon_bins(args.horizon_bins)
    tcond_bins     = parse_horizon_bins(args.tcond_bins)
    quantiles_list = parse_csv_floats(args.quantiles)
    quantiles_jnp  = jnp.array(quantiles_list, dtype=jnp.float32)

    rng = jax.random.PRNGKey(0)
    nlls, ates, true_ates = [], [], []
    # joint_coverage_per_batch = []   # coverage-with-quantiles disabled
    crps_per_batch = []
    energy_per_batch = []
    variogram_per_batch = []
    # hbin_outlier_per_batch = []     # coverage-with-quantiles disabled
    hbin_crps_per_batch      = []
    hbin_energy_per_batch    = []
    hbin_variogram_per_batch = []
    hbin_counts_per_batch    = []
    tcond_crps_per_batch      = []
    tcond_energy_per_batch    = []
    tcond_variogram_per_batch = []
    tcond_counts_per_batch    = []
    ate_dicts_json = []
    nll_split_buf, crps_split_buf, es_split_buf, vs_split_buf = {}, {}, {}, {}
    # cov_split_buf — coverage-with-quantiles disabled
    ate_mae_split_buf, ate_rmse_split_buf = {}, {}
    n_batches = min(args.n_batches, N // args.batch_size)
    print(f"Evaluating {n_batches} batches ...", flush=True)

    eval_slc = slice(0, n_batches * args.batch_size)
    basic_metrics = compute_basic_metrics(
        jnp.array(dm_all[eval_slc]),
        jnp.array(x_all[eval_slc]),
    )
    print(f"basic metrics: {basic_metrics}", flush=True)

    D = dm_all.shape[-1]
    # Per-dim scale: vars by std(dm), time by std(horizon). Same scale (and the
    # same horizon time coordinate) is used for global and binned metrics.
    es_scale = jnp.array(compute_es_scale(dm_all[eval_slc], x_all[eval_slc]))  # (D,)

    for i in range(n_batches):
        slc    = slice(i * args.batch_size, (i + 1) * args.batch_size)
        dm_np  = dm_all[slc]
        x_np   = x_all[slc]
        iv_np  = iv_all[slc]
        gr_np  = graphs_all[slc]
        rng, hbin_key = jax.random.split(rng, 2)

        try:
            w_np, means_orig, L_orig, covs_orig, log_std_sum = _get_batch_gmm(
                model, dm_np, x_np, iv_np, device)

            nll = _compute_nll(w_np, means_orig, L_orig, x_np, log_std_sum, device)
            nlls.append(nll)

            samples_np = _draw_samples(w_np, means_orig, L_orig, args.ate_samples, device)
            samples_jnp = jnp.array(samples_np)
            dm_jnp = jnp.array(dm_np)
            x_jnp  = jnp.array(x_np)
            iv_jnp = jnp.array(iv_np)
            last_dm = jnp.asarray(np.asarray(dm_np)[:, :, -1].max(axis=1))  # (B,) horizon origin

            # ATE = predicted interventional mean minus observational mean (the
            # same estimand as true_ates = mean(x) - mean(dm) below).
            ates.append(float(jnp.mean(samples_jnp[..., :-1]))
                        - float(np.mean(dm_np[..., :-1])))

            try:
                crps = compute_crps_from_samples(samples_jnp, jnp.array(x_np))
                crps_per_batch.append(np.asarray(crps).tolist())
            except Exception as e:
                print(f"  [batch {i}] CRPS skipped: {e}")
                crps_per_batch.append(None)

            try:
                es = compute_energy_score_from_samples(
                    samples_jnp, jnp.array(x_np), scale=es_scale,
                    time_origin=last_dm)
                energy_per_batch.append(es)
            except Exception as e:
                print(f"  [batch {i}] Energy Score skipped: {e}")
                energy_per_batch.append(None)

            try:
                vs = compute_variogram_score_from_samples(
                    samples_jnp, jnp.array(x_np), scale=es_scale,
                    time_origin=last_dm)
                variogram_per_batch.append(vs)
            except Exception as e:
                print(f"  [batch {i}] Variogram Score skipped: {e}")
                variogram_per_batch.append(None)

            try:
                import distrax
                dist = distrax.MixtureSameFamily(
                    distrax.Categorical(probs=jnp.array(w_np)),
                    distrax.MultivariateNormalFullCovariance(
                        loc=jnp.array(means_orig),
                        covariance_matrix=jnp.array(covs_orig),
                    ),
                )

                # try:
                #     jc = compute_joint_coverage_from_dist(
                #         dist, x_jnp, quantiles_jnp, rng=joint_key)
                #     joint_coverage_per_batch.append(np.asarray(jc).tolist())
                # except Exception as je:
                #     print(f"  [batch {i}] joint coverage skipped: {je}")
                #     joint_coverage_per_batch.append(None)

                gr_jnp_inner = jnp.array(gr_np)
                iv_jnp_inner = jnp.array(iv_np)
                try:
                    for k, v in compute_split_nll_from_dist(
                            dist, x_jnp, iv_jnp_inner, gr_jnp_inner).items():
                        nll_split_buf.setdefault(k, []).append(v)
                except Exception as e:
                    print(f"  [batch {i}] split NLL skipped: {e}")
                # try:
                #     for k, v in compute_split_joint_coverage_from_dist(
                #             dist, x_jnp, iv_jnp_inner, gr_jnp_inner,
                #             quantiles_jnp, rng=cov_split_key).items():
                #         cov_split_buf.setdefault(k, []).append(v)
                # except Exception as e:
                #     print(f"  [batch {i}] split coverage skipped: {e}")

                try:
                    hbin = compute_horizon_binned_metrics_from_samples(
                        samples_jnp, dm_jnp, x_jnp, horizon_bins,
                        es_scale=es_scale)
                    # hbin_outlier_per_batch.append(np.asarray(hbin["outlier_fractions"]).tolist())
                    hbin_crps_per_batch.append(np.asarray(hbin["cond_crps"]).tolist())
                    hbin_energy_per_batch.append(np.asarray(hbin["cond_energy"]).tolist())
                    hbin_variogram_per_batch.append(np.asarray(hbin["cond_variogram"]).tolist())
                    hbin_counts_per_batch.append(np.asarray(hbin["bin_counts"]).tolist())
                except Exception as he:
                    print(f"  [batch {i}] horizon-binned metrics skipped: {he}")
                    # hbin_outlier_per_batch.append(None)
                    hbin_crps_per_batch.append(None)
                    hbin_energy_per_batch.append(None)
                    hbin_variogram_per_batch.append(None)
                    hbin_counts_per_batch.append(None)
            except Exception as e:
                print(f"  [batch {i}] dist build skipped: {e}")
                # joint_coverage_per_batch.append(None)
                # hbin_outlier_per_batch.append(None)
                hbin_crps_per_batch.append(None)
                hbin_energy_per_batch.append(None)
                hbin_variogram_per_batch.append(None)
                hbin_counts_per_batch.append(None)

            # Exact-time conditional metrics on the original-space GMM (the
            # joint over (vars, time) is conditioned on each observed t via
            # the Schur complement).
            try:
                tc = compute_tcond_metrics_from_gmm_np(
                    w_np, means_orig, covs_orig, dm_np, x_np, tcond_bins,
                    n_samples=args.tcond_samples,
                    es_scale=np.asarray(es_scale), seed=i)
                tcond_crps_per_batch.append(np.asarray(tc["tcond_crps"]).tolist())
                tcond_energy_per_batch.append(np.asarray(tc["tcond_energy"]).tolist())
                tcond_variogram_per_batch.append(np.asarray(tc["tcond_variogram"]).tolist())
                tcond_counts_per_batch.append(np.asarray(tc["tcond_counts"]).tolist())
            except Exception as e:
                print(f"  [batch {i}] tcond metrics skipped: {e}")
                tcond_crps_per_batch.append(None)
                tcond_energy_per_batch.append(None)
                tcond_variogram_per_batch.append(None)
                tcond_counts_per_batch.append(None)

            try:
                ate_full = compute_ate_from_samples(samples_jnp, dm_jnp, x_jnp, iv_jnp)
                ate_dicts_json.append(ate_dict_to_json(ate_full))
            except Exception as e:
                print(f"  [batch {i}] ATE eval skipped: {e}")
                ate_dicts_json.append(None)


            # ------- 3-way split metrics (sample-based, no dist needed) -------
            gr_jnp = jnp.array(gr_np)
            try:
                for k, v in compute_split_crps_from_samples(
                        samples_jnp, x_jnp, iv_jnp, gr_jnp).items():
                    crps_split_buf.setdefault(k, []).append(v)
            except Exception as e:
                print(f"  [batch {i}] split CRPS skipped: {e}")
            try:
                for k, v in compute_split_energy_from_samples(
                        samples_jnp, x_jnp, iv_jnp, gr_jnp, scale=es_scale).items():
                    es_split_buf.setdefault(k, []).append(v)
            except Exception as e:
                print(f"  [batch {i}] split Energy skipped: {e}")
            try:
                for k, v in compute_split_variogram_from_samples(
                        samples_jnp, x_jnp, iv_jnp, gr_jnp, scale=es_scale, time_origin=last_dm).items():
                    vs_split_buf.setdefault(k, []).append(v)
            except Exception as e:
                print(f"  [batch {i}] split Variogram skipped: {e}")
            try:
                for k, v in compute_split_ate_from_samples(
                        samples_jnp, dm_jnp, x_jnp, iv_jnp, gr_jnp).items():
                    ate_mae_split_buf.setdefault(k, []).append(v["ate_mae"])
                    ate_rmse_split_buf.setdefault(k, []).append(v["ate_rmse"])
            except Exception as e:
                print(f"  [batch {i}] split ATE skipped: {e}")

        except Exception as e:
            print(f"  [batch {i}] failed: {e}")
        # Pad every per-batch list to length i+1 — handles both full failures
        # and mid-batch failures (after some lists were already appended)
        # without gaps or double-appends.
        for lst in (nlls, ates):
            if len(lst) < i + 1:
                lst.append(float("nan"))
        for lst in (crps_per_batch, energy_per_batch, variogram_per_batch,
                    hbin_crps_per_batch, hbin_energy_per_batch,
                    hbin_variogram_per_batch, hbin_counts_per_batch,
                    tcond_crps_per_batch, tcond_energy_per_batch,
                    tcond_variogram_per_batch, tcond_counts_per_batch,
                    ate_dicts_json):
            if len(lst) < i + 1:
                lst.append(None)

        true_ates.append(
            float(np.mean(x_np[..., :-1])) - float(np.mean(dm_np[..., :-1])))

        if (i + 1) % 10 == 0:
            print(f"  batch {i+1}/{n_batches}", flush=True)

    valid_nlls = [v for v in nlls if not np.isnan(v)]
    results = {
        "nlls":             nlls,
        "ates":             ates,
        "true_ates":        true_ates,
        "basic_metrics":    basic_metrics,
        "horizon_bins":     horizon_bins,
        "quantiles":        quantiles_list,
        # "joint_coverage":   joint_coverage_per_batch,            # coverage-with-quantiles disabled
        "crps_per_var":     crps_per_batch,
        "energy_score":     energy_per_batch,
        "variogram_score":  variogram_per_batch,
        # "hbin_outlier_fractions": hbin_outlier_per_batch,        # coverage-with-quantiles disabled
        "hbin_cond_crps":         hbin_crps_per_batch,
        "hbin_cond_energy":       hbin_energy_per_batch,
        "hbin_cond_variogram":    hbin_variogram_per_batch,
        "hbin_counts":            hbin_counts_per_batch,
        "tcond_bins":             tcond_bins,
        "tcond_crps":             tcond_crps_per_batch,
        "tcond_energy":           tcond_energy_per_batch,
        "tcond_variogram":        tcond_variogram_per_batch,
        "tcond_counts":           tcond_counts_per_batch,
        "ate_full":         ate_dicts_json,
        "ate_method":       "sample_based",
        "splits":               ["full", "desc", "nondesc"],
        "nll_split":            nll_split_buf,
        "crps_split":           crps_split_buf,
        "energy_split":         es_split_buf,
        "variogram_split":      vs_split_buf,
        # "joint_coverage_split": cov_split_buf,                   # coverage-with-quantiles disabled
        "ate_mae_split":        ate_mae_split_buf,
        "ate_rmse_split":       ate_rmse_split_buf,
    }
    with open(args.output_path, "w") as f:
        json.dump(results, f)
    print(f"Saved results to {args.output_path}", flush=True)
    if valid_nlls:
        print(f"  mean NLL: {np.mean(valid_nlls):.4f}  mean ATE: {np.nanmean(ates):.4f}",
              flush=True)
    valid_es = [v for v in energy_per_batch if v is not None]
    if valid_es:
        print(f"  mean joint Energy Score (standardized): {np.mean(valid_es):.4f}", flush=True)
    valid_vs = [v for v in variogram_per_batch if v is not None]
    if valid_vs:
        print(f"  mean Variogram Score (standardized):    {np.mean(valid_vs):.4f}", flush=True)
    valid_crps = [v for v in crps_per_batch if v is not None]
    if valid_crps:
        print(f"  mean joint CRPS (per dim incl. time): {np.mean(valid_crps, axis=0)}", flush=True)
    valid_hen = [v for v in hbin_energy_per_batch if v is not None]
    if valid_hen:
        counts = np.asarray([c for c, v in zip(hbin_counts_per_batch, hbin_energy_per_batch) if v is not None])
        vals   = np.asarray(valid_hen)
        weighted = np.nansum(vals * counts, axis=0) / np.maximum(counts.sum(axis=0), 1)
        print(f"  horizon bins: {horizon_bins}", flush=True)
        print(f"  mean conditional Energy Score per horizon-bin: {weighted}", flush=True)
    valid_hvs = [v for v in hbin_variogram_per_batch if v is not None]
    if valid_hvs:
        counts = np.asarray([c for c, v in zip(hbin_counts_per_batch, hbin_variogram_per_batch) if v is not None])
        vals   = np.asarray(valid_hvs)
        weighted = np.nansum(vals * counts, axis=0) / np.maximum(counts.sum(axis=0), 1)
        print(f"  mean conditional Variogram Score per horizon-bin: {weighted}", flush=True)
    valid_hcrps = [v for v in hbin_crps_per_batch if v is not None]
    if valid_hcrps:
        counts = np.asarray([c for c, v in zip(hbin_counts_per_batch, hbin_crps_per_batch) if v is not None])
        vals   = np.asarray(valid_hcrps)
        weighted = np.nansum(vals * counts[..., None], axis=0) / np.maximum(counts.sum(axis=0)[:, None], 1)
        print(f"  mean conditional CRPS per horizon-bin (B × M):\n{weighted}", flush=True)
    valid_ate = [a for a in ate_dicts_json if a is not None]
    if valid_ate:
        print(f"  mean ATE MAE:  {np.mean([a['ate_mae']  for a in valid_ate]):.4f}"
              f"  mean ATE RMSE: {np.mean([a['ate_rmse'] for a in valid_ate]):.4f}",
              flush=True)

    def _split_mean(buf):
        out = {}
        for k, vs in buf.items():
            clean = [v for v in vs if v is not None and not (isinstance(v, float) and np.isnan(v))]
            out[k] = float(np.mean(clean)) if clean else float("nan")
        return out

    def _print_split(name, buf):
        m = _split_mean(buf)
        print(f"  {name:<22}  full={m.get('full', float('nan')):.4f}  "
              f"desc={m.get('desc', float('nan')):.4f}  "
              f"nondesc={m.get('nondesc', float('nan')):.4f}", flush=True)

    print_tcond_summary(tcond_bins, tcond_crps_per_batch, tcond_energy_per_batch,
                        tcond_variogram_per_batch, tcond_counts_per_batch)
    print("  -- time-joint-marginal splits --", flush=True)
    _print_split("split NLL",          nll_split_buf)
    _print_split("split CRPS",         crps_split_buf)
    _print_split("split Energy Score", es_split_buf)
    _print_split("split Variogram",    vs_split_buf)
    _print_split("split ATE MAE",      ate_mae_split_buf)
    _print_split("split ATE RMSE",     ate_rmse_split_buf)


if __name__ == "__main__":
    main(tyro.cli(Args))
