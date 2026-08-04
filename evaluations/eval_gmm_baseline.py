"""
GMM conditioning baseline: fit a Gaussian Mixture Model to observational data
and query the interventional distribution by conditioning each component
analytically, then re-weighting by the posterior probability of the intervention
value under each component's marginal.

This is theoretically wrong (conditioning != intervening under Pearl's do-calculus),
but serves as a stronger non-causal baseline than a single MVN.

Algorithm per batch element b:
  1. Fit GMM (K components, full covariance) to dm[b]  (n_obs × D)
  2. Identify intervention target j = argmax |iv[b, :M]|
  3. Set interv_value = mean(x[b, :, j])
  4. For each component k, condition on X_j = interv_value via Schur complement:
       cond_mu_k  = mu_k[-j] + Σ_k[-j,j] / Σ_k[j,j] * (v - mu_k[j])
       cond_cov_k = Σ_k[-j,-j] - Σ_k[-j,j] Σ_k[j,-j] / Σ_k[j,j]
  5. Posterior weights: w_k(v) ∝ w_k · N(v; mu_k[j], Σ_k[j,j])
  6. Draw S samples from the resulting conditional GMM; fill X_j = interv_value

NLL is the log-mixture-density over the conditional (D-1 dim) distribution.
Time-column affine correction: the GMM is fitted to dm's time window (its
  center AND its spread), while x lives in the interventional window. A
  per-element affine map t_data = (t_gmm - mean_dm)*s + mean_x with
  s = std(x time)/std(dm time) is applied to sampled time values; scoring maps
  x's time values through the inverse and adds the change-of-variables term
  log(s) per point to the NLL (a pure shift has no such term; a rescale does).
  Without the scale part, x times near the window edges sit tens of sigma from
  the GMM's narrow time marginal and the joint NLL is dominated by hundreds of
  nats of time-density error instead of data-dim quality.

Usage:
  python eval_gmm_baseline.py \
    --test-data-path ./data/generated/full025chuncks_mean_5000_5perscm_5inttraj_subsampled_test.joblib \
    --output-path ./evaluations/results_gmm_baseline.json \
    [--n-components 8] [--n-batches 60] [--batch-size 64] [--ate-samples 50] \
    [--horizon-bins "1,34,67,100"]
"""

import sys
import os
os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm as sp_norm
from sklearn.mixture import GaussianMixture
import joblib
from dataclasses import dataclass
import tyro

from eval_common import (
    compute_basic_metrics,
    compute_es_scale,
    compute_crps_from_samples,
    compute_energy_score_from_samples,
    compute_variogram_score_from_samples,
    compute_horizon_binned_metrics_from_samples,
    compute_tcond_metrics_from_gmm_np,
    print_tcond_summary,
    compute_ate_from_samples,
    compute_split_crps_from_samples,
    compute_split_energy_from_samples,
    compute_split_variogram_from_samples,
    compute_split_ate_from_samples,
    ate_dict_to_json,
    parse_horizon_bins,
)


@dataclass
class Args:
    test_data_path: str
    output_path: str = "./evaluations/results_gmm_baseline.json"
    n_components: int = 8
    n_batches: int = 100_000  # default: evaluate full dataset
    batch_size: int = 512
    ate_samples: int = 50
    horizon_bins: str = "0,25,50,75,100"
    # Exact-time conditional metrics: bin edges and per-t conditional samples.
    tcond_bins: str = "0,20,40,60,80,100"
    tcond_samples: int = 50
    # Covariance regularization (sklearn reg_covar + conditioning jitter).
    # With 8 full-cov components on only 50 obs points, tiny reg (1e-5/1e-6)
    # yields near-singular fitted covariances and absurd test NLLs (hundreds of
    # nats/point from variance underestimation, not from prediction quality).
    # 1e-2 keeps the baseline honest: probe on full025 test, 40 chunks —
    # mean NLL 489 (reg 1e-6) -> 31 (reg 1e-2) at K=8.
    jitter: float = 1e-2


def _condition_gmm(dm_b: np.ndarray, x_b: np.ndarray,
                   j: int, n_components: int, jitter: float) -> tuple:
    """Fit a GMM to dm_b and condition on X_j = mean(x_b[:, j]).

    Returns (post_weights, cond_mus, cond_covs, interv_value, other_idx).
      post_weights : (K,)          posterior mixture weights given X_j = v
      cond_mus     : (K, D-1)     conditional component means
      cond_covs    : (K, D-1, D-1) conditional component covariances
    Raises ValueError / LinAlgError on numerical failure.
    """
    D = dm_b.shape[1]
    other_idx = [k for k in range(D) if k != j]

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        reg_covar=jitter,
        random_state=0,
        max_iter=200,
    )
    gmm.fit(dm_b)

    weights = gmm.weights_       # (K,)
    means   = gmm.means_         # (K, D)
    covs    = gmm.covariances_   # (K, D, D)
    K = n_components
    interv_value = float(x_b[:, j].mean())

    cond_mus   = np.empty((K, D - 1))
    cond_covs  = np.empty((K, D - 1, D - 1))
    log_marg_j = np.empty(K)

    for k in range(K):
        mu_k     = means[k]
        cov_k    = covs[k]
        cov_jj_k = max(float(cov_k[j, j]), 1e-12)
        cov_oj_k = cov_k[np.ix_(other_idx, [j])][:, 0]   # (D-1,)
        cov_oo_k = cov_k[np.ix_(other_idx, other_idx)]   # (D-1, D-1)

        cond_mus[k]  = (mu_k[other_idx]
                        + cov_oj_k * (interv_value - mu_k[j]) / cov_jj_k)
        cond_covs[k] = (cov_oo_k
                        - np.outer(cov_oj_k, cov_oj_k) / cov_jj_k
                        + jitter * np.eye(D - 1))

        log_marg_j[k] = sp_norm.logpdf(
            interv_value, loc=mu_k[j], scale=np.sqrt(cov_jj_k))

    # Posterior: w_k * N(v | mu_k[j], Sigma_k[j,j]), normalised.
    log_post = np.log(np.clip(weights, 1e-300, None)) + log_marg_j
    log_post -= logsumexp(log_post)
    post_weights = np.exp(log_post)

    return post_weights, cond_mus, cond_covs, interv_value, other_idx


def _sample_cond_gmm(post_weights, cond_mus, cond_covs,
                     n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n_samples from the conditional GMM. Returns (n_samples, D-1)."""
    K = len(post_weights)
    comp_idx = rng.choice(K, size=n_samples, p=post_weights)
    out = np.empty((n_samples, cond_mus.shape[1]))
    for k in range(K):
        mask = comp_idx == k
        n_k = int(mask.sum())
        if n_k > 0:
            out[mask] = rng.multivariate_normal(cond_mus[k], cond_covs[k], size=n_k)
    return out


def _nll_cond_gmm(post_weights, cond_mus, cond_covs, x_others: np.ndarray) -> float:
    """NLL of x_others (T, d) under the conditional GMM."""
    from scipy.stats import multivariate_normal as sp_mvn
    K = len(post_weights)
    log_w = np.log(np.clip(post_weights, 1e-300, None))
    log_probs = np.stack(
        [sp_mvn.logpdf(x_others, mean=cond_mus[k], cov=cond_covs[k])
         for k in range(K)],
        axis=1,
    )                                                        # (T, K)
    log_mix = logsumexp(log_probs + log_w[None, :], axis=1) # (T,)
    return float(-np.mean(log_mix))


def _get_descendants(adj, node):
    """BFS descendants of `node` in adjacency matrix (adj[i,j]=1 means i→j)."""
    adj = np.asarray(adj)
    n = adj.shape[0]
    desc, visited, queue = set(), {node}, [node]
    while queue:
        cur = queue.pop(0)
        if cur != node:
            desc.add(cur)
        for child in range(n):
            if adj[cur, child] == 1 and child not in visited:
                visited.add(child)
                queue.append(child)
    return desc


def _split_nll_cond_gmm(post_w, cond_mus, cond_covs, other_idx,
                         j, M, gr_b, x_b, t_affine) -> dict:
    """Compute split NLL (full / desc / nondesc) by marginalizing the
    conditional GMM.

    other_idx: list of D-dim indices in the GMM (len = D-1, time = last).
    j: intervened variable (0 <= j < M).
    M: number of non-time variables (D = M + 1).
    gr_b: (M, M) adjacency matrix.
    x_b: (T, D) interventional samples (absolute time in last col).
    t_affine: (mu_dm_t, mu_x_t, t_scale) — x time is mapped into GMM time
        coordinates via t_gmm = (t - mu_x_t)/t_scale + mu_dm_t before scoring,
        and the change-of-variables term log(t_scale) is added to each NLL.

    The marginal of a GMM to a subset of dims is a GMM with the same weights
    and the sub-selected means / covariances — no extra computation needed.
    Time (original dim M) is always included in each split's joint marginal,
    consistent with compute_split_nll_from_dist in eval_common.py.
    """
    mu_dm_t, mu_x_t, t_scale = t_affine
    orig_to_gmm = {v: k for k, v in enumerate(other_idx)}
    desc    = _get_descendants(gr_b, j)
    nondesc = set(range(M)) - desc - {j}

    results = {}
    for split_name, var_set in [("full",    set(range(M)) - {j}),
                                 ("desc",    desc),
                                 ("nondesc", nondesc)]:
        if not var_set:
            results[split_name] = float("nan")
            continue
        # Include time (original dim M, last in other_idx).
        orig_dims  = sorted(var_set) + [M]            # original D-dim indices
        gmm_dims   = [orig_to_gmm[v] for v in orig_dims]

        mus_marg  = cond_mus[:, gmm_dims]
        covs_marg = cond_covs[np.ix_(np.arange(len(post_w)), gmm_dims, gmm_dims)]

        x_sub = x_b[:, orig_dims].copy()              # (T, |dims|)
        x_sub[:, -1] = (x_sub[:, -1] - mu_x_t) / t_scale + mu_dm_t

        try:
            results[split_name] = (_nll_cond_gmm(post_w, mus_marg, covs_marg, x_sub)
                                   + float(np.log(t_scale)))
        except Exception:
            results[split_name] = float("nan")

    return results


def _make_batch_samples(dm: np.ndarray, x: np.ndarray, iv: np.ndarray,
                        graphs: np.ndarray,
                        n_samples: int, n_components: int, jitter: float,
                        rng: np.random.Generator) -> tuple:
    """Produce (n_samples, B, D) samples, per-element NLL, and split NLL dicts.

    Returns (samples_all, nlls, nll_split_list, tcond_params) where:
      samples_all   : (n_samples, B, D)
      nlls          : (B,)  — NLL of the full conditional (D-1 dim) GMM
      nll_split_list: list[dict|None] length B — {"full","desc","nondesc"} NLLs
      tcond_params  : dict of stacked per-row conditional-GMM parameters for
                      compute_tcond_metrics_from_gmm_np (Gaussian dims are the
                      non-intervened vars + time-in-GMM-coords, time last).
    """
    B, n_obs, D = dm.shape
    M = D - 1
    samples_all    = np.full((n_samples, B, D), np.nan, dtype=np.float32)
    nlls           = np.full(B, np.nan, dtype=np.float64)
    nll_split_list = [None] * B
    Dc = D - 1                              # conditional GMM dims (vars-j + time)
    tc = {
        "w":        np.full((B, n_components), np.nan),
        "mus":      np.full((B, n_components, Dc), np.nan),
        "covs":     np.full((B, n_components, Dc, Dc), np.nan),
        "var_dims": np.zeros((B, Dc - 1), dtype=np.int64),
        "fill_dim": np.zeros(B, dtype=np.int64),
        "fill_value": np.full(B, np.nan),
        "t_mu_x":   np.full(B, np.nan),
        "t_scale":  np.full(B, np.nan),
        "t_mu_dm":  np.full(B, np.nan),
        "valid":    np.zeros(B, dtype=bool),
    }

    for b in range(B):
        iv_b = iv[b]
        j    = int(np.argmax(np.abs(iv_b[:M])))
        dm_b = dm[b].astype(np.float64)
        x_b  = x[b].astype(np.float64)
        gr_b = np.asarray(graphs[b])

        try:
            post_w, cond_mus, cond_covs, interv_value, other_idx = _condition_gmm(
                dm_b, x_b, j, n_components, jitter)

            # Affine map aligning the GMM's time marginal (fitted on the
            # observational window) with the interventional window: match the
            # center AND the spread, not just the center — otherwise x times
            # near the window edges are tens of sigma out and the joint NLL is
            # dominated by time-density error. Time is always the last column
            # (j < M guaranteed) in both D-dim and (D-1)-dim spaces.
            #   forward (GMM -> data):  t_data = (t - mu_dm_t)*t_scale + mu_x_t
            #   inverse (data -> GMM):  t_gmm  = (t - mu_x_t)/t_scale + mu_dm_t
            #   density: log p_data(t) = log p_gmm(t_gmm) - log(t_scale)
            mu_dm_t = float(dm_b[:, -1].mean())
            mu_x_t  = float(x_b[:, -1].mean())
            t_scale = max(float(x_b[:, -1].std()), 1e-9) / \
                      max(float(dm_b[:, -1].std()), 1e-9)

            s_other = _sample_cond_gmm(post_w, cond_mus, cond_covs, n_samples, rng)
            s_other[:, -1] = (s_other[:, -1] - mu_dm_t) * t_scale + mu_x_t

            full_s = np.concatenate(
                [s_other[:, :j],
                 np.full((n_samples, 1), interv_value),
                 s_other[:, j:]], axis=1)                          # (S, D)
            samples_all[:, b, :] = full_s.astype(np.float32)

            x_others = x_b[:, other_idx].copy()                   # (T, D-1)
            x_others[:, -1] = (x_others[:, -1] - mu_x_t) / t_scale + mu_dm_t
            nlls[b] = (_nll_cond_gmm(post_w, cond_mus, cond_covs, x_others)
                       + float(np.log(t_scale)))

            nll_split_list[b] = _split_nll_cond_gmm(
                post_w, cond_mus, cond_covs, other_idx,
                j, M, gr_b, x_b, (mu_dm_t, mu_x_t, t_scale))

            tc["w"][b]          = post_w
            tc["mus"][b]        = cond_mus
            tc["covs"][b]       = cond_covs
            tc["var_dims"][b]   = other_idx[:-1]      # non-intervened vars
            tc["fill_dim"][b]   = j
            tc["fill_value"][b] = interv_value
            tc["t_mu_x"][b]     = mu_x_t
            tc["t_scale"][b]    = t_scale
            tc["t_mu_dm"][b]    = mu_dm_t
            tc["valid"][b]      = True

        except (np.linalg.LinAlgError, ValueError):
            pass  # nans remain

    return samples_all, nlls, nll_split_list, tc


def main(args: Args) -> None:
    print(f"Loading data from {args.test_data_path} ...", flush=True)
    raw = joblib.load(args.test_data_path)
    dm_all, x_all, graphs_all, iv_all = zip(*raw)
    dm_all     = np.array(dm_all,     dtype=np.float32)
    x_all      = np.array(x_all,      dtype=np.float32)
    graphs_all = np.array(graphs_all, dtype=np.int32)
    iv_all     = np.array(iv_all,     dtype=np.float32)
    N = dm_all.shape[0]
    print(f"  N={N}, dm shape {dm_all.shape}", flush=True)
    print(f"  GMM components: {args.n_components}", flush=True)

    horizon_bins = parse_horizon_bins(args.horizon_bins)
    tcond_bins = parse_horizon_bins(args.tcond_bins)
    n_batches = min(args.n_batches, N // args.batch_size)
    print(f"Evaluating {n_batches} batches ...", flush=True)

    eval_slc = slice(0, n_batches * args.batch_size)
    basic_metrics = compute_basic_metrics(
        jnp.asarray(dm_all[eval_slc]), jnp.asarray(x_all[eval_slc]))
    print(f"basic metrics: {basic_metrics}", flush=True)

    es_scale = compute_es_scale(dm_all[eval_slc], x_all[eval_slc])

    nlls_all             = []
    energy_per_batch     = []
    variogram_per_batch  = []
    crps_per_batch       = []
    hbin_crps_per_batch      = []
    hbin_energy_per_batch    = []
    hbin_variogram_per_batch = []
    hbin_counts_per_batch    = []
    tcond_crps_per_batch      = []
    tcond_energy_per_batch    = []
    tcond_variogram_per_batch = []
    tcond_counts_per_batch    = []
    ate_dicts_json = []
    crps_split_buf, es_split_buf, vs_split_buf = {}, {}, {}
    ate_mae_split_buf, ate_rmse_split_buf = {}, {}
    nll_split_buf: dict = {}

    base_rng = np.random.default_rng(0)

    for i in range(n_batches):
        slc    = slice(i * args.batch_size, (i + 1) * args.batch_size)
        dm_b   = dm_all[slc]
        x_b    = x_all[slc]
        iv_b   = iv_all[slc]
        gr_b   = graphs_all[slc]
        last_dm = jnp.asarray(dm_b[:, :, -1].max(axis=1))

        rng_i = np.random.default_rng(base_rng.integers(2**31))
        samples_np, nlls, nll_split_list, tc_params = _make_batch_samples(
            dm_b, x_b, iv_b, gr_b,
            args.ate_samples, args.n_components, args.jitter, rng_i)

        # Exact-time conditional metrics: condition each row's conditional GMM
        # (vars-j + time) on every observed time step. Time is mapped into the
        # GMM's internal coordinates by the affine correction; the intervened
        # variable is re-inserted at its do-value.
        try:
            tcm = compute_tcond_metrics_from_gmm_np(
                tc_params["w"], tc_params["mus"], tc_params["covs"],
                dm_b, x_b, tcond_bins,
                n_samples=args.tcond_samples, es_scale=np.asarray(es_scale),
                seed=i, var_dims=tc_params["var_dims"],
                fill_dim=tc_params["fill_dim"], fill_value=tc_params["fill_value"],
                t_map=(tc_params["t_mu_x"], tc_params["t_scale"], tc_params["t_mu_dm"]),
                valid_rows=tc_params["valid"])
            tcond_crps_per_batch.append(np.asarray(tcm["tcond_crps"]).tolist())
            tcond_energy_per_batch.append(np.asarray(tcm["tcond_energy"]).tolist())
            tcond_variogram_per_batch.append(np.asarray(tcm["tcond_variogram"]).tolist())
            tcond_counts_per_batch.append(np.asarray(tcm["tcond_counts"]).tolist())
        except Exception as e:
            print(f"  [batch {i}] tcond metrics skipped: {e}")
            tcond_crps_per_batch.append(None)
            tcond_energy_per_batch.append(None)
            tcond_variogram_per_batch.append(None)
            tcond_counts_per_batch.append(None)

        valid_nlls = nlls[~np.isnan(nlls)]
        if valid_nlls.size > 0:
            nlls_all.append(float(np.mean(valid_nlls)))

        for split_d in nll_split_list:
            if split_d is None:
                continue
            for k, v in split_d.items():
                if v is not None and not np.isnan(v):
                    nll_split_buf.setdefault(k, []).append(v)

        samples_j = jnp.asarray(samples_np)
        x_j       = jnp.asarray(x_b)
        dm_j      = jnp.asarray(dm_b)
        es_j      = jnp.asarray(es_scale)

        try:
            energy_per_batch.append(compute_energy_score_from_samples(
                samples_j, x_j, scale=es_j, time_origin=last_dm))
        except Exception as e:
            print(f"  [batch {i}] ES skipped: {e}")
            energy_per_batch.append(None)

        try:
            variogram_per_batch.append(compute_variogram_score_from_samples(
                samples_j, x_j, scale=es_j, time_origin=last_dm))
        except Exception as e:
            print(f"  [batch {i}] VS skipped: {e}")
            variogram_per_batch.append(None)

        try:
            crps = compute_crps_from_samples(samples_j, x_j)
            crps_per_batch.append(np.asarray(crps).tolist())
        except Exception as e:
            print(f"  [batch {i}] CRPS skipped: {e}")
            crps_per_batch.append(None)

        try:
            hbin = compute_horizon_binned_metrics_from_samples(
                samples_j, dm_j, x_j, horizon_bins, es_scale=es_j, seed=i)
            hbin_crps_per_batch.append(np.asarray(hbin["cond_crps"]).tolist())
            hbin_energy_per_batch.append(np.asarray(hbin["cond_energy"]).tolist())
            hbin_variogram_per_batch.append(np.asarray(hbin["cond_variogram"]).tolist())
            hbin_counts_per_batch.append(np.asarray(hbin["bin_counts"]).tolist())
        except Exception as e:
            print(f"  [batch {i}] hbin skipped: {e}")
            hbin_crps_per_batch.append(None)
            hbin_energy_per_batch.append(None)
            hbin_variogram_per_batch.append(None)
            hbin_counts_per_batch.append(None)

        try:
            ate = compute_ate_from_samples(samples_j, dm_j, x_j, jnp.asarray(iv_b))
            ate_dicts_json.append(ate_dict_to_json(ate))
        except Exception as e:
            print(f"  [batch {i}] ATE skipped: {e}")
            ate_dicts_json.append(None)

        try:
            for k, v in compute_split_crps_from_samples(
                    samples_j, x_j, jnp.asarray(iv_b), jnp.asarray(gr_b)).items():
                crps_split_buf.setdefault(k, []).append(v)
        except Exception as e:
            print(f"  [batch {i}] split CRPS skipped: {e}")

        try:
            for k, v in compute_split_energy_from_samples(
                    samples_j, x_j, jnp.asarray(iv_b), jnp.asarray(gr_b),
                    scale=es_j).items():
                es_split_buf.setdefault(k, []).append(v)
        except Exception as e:
            print(f"  [batch {i}] split Energy skipped: {e}")

        try:
            for k, v in compute_split_variogram_from_samples(
                    samples_j, x_j, jnp.asarray(iv_b), jnp.asarray(gr_b),
                    scale=es_j, time_origin=last_dm).items():
                vs_split_buf.setdefault(k, []).append(v)
        except Exception as e:
            print(f"  [batch {i}] split Variogram skipped: {e}")

        try:
            for k, v in compute_split_ate_from_samples(
                    samples_j, dm_j, x_j,
                    jnp.asarray(iv_b), jnp.asarray(gr_b)).items():
                ate_mae_split_buf.setdefault(k, []).append(v["ate_mae"])
                ate_rmse_split_buf.setdefault(k, []).append(v["ate_rmse"])
        except Exception as e:
            print(f"  [batch {i}] split ATE skipped: {e}")

        if (i + 1) % 10 == 0:
            print(f"  batch {i+1}/{n_batches}", flush=True)

    results = {
        "basic_metrics":       basic_metrics,
        "horizon_bins":        horizon_bins,
        "n_components":        args.n_components,
        "nlls":                nlls_all,
        "crps_per_var":        crps_per_batch,
        "energy_score":        energy_per_batch,
        "variogram_score":     variogram_per_batch,
        "hbin_cond_crps":      hbin_crps_per_batch,
        "hbin_cond_energy":    hbin_energy_per_batch,
        "hbin_cond_variogram": hbin_variogram_per_batch,
        "hbin_counts":         hbin_counts_per_batch,
        "tcond_bins":          tcond_bins,
        "tcond_crps":          tcond_crps_per_batch,
        "tcond_energy":        tcond_energy_per_batch,
        "tcond_variogram":     tcond_variogram_per_batch,
        "tcond_counts":        tcond_counts_per_batch,
        "ate_full":            ate_dicts_json,
        "ate_method":          "sample_based",
        "splits":              ["full", "desc", "nondesc"],
        "nll_split":           nll_split_buf,
        "crps_split":          crps_split_buf,
        "energy_split":        es_split_buf,
        "variogram_split":     vs_split_buf,
        "ate_mae_split":       ate_mae_split_buf,
        "ate_rmse_split":      ate_rmse_split_buf,
    }
    with open(args.output_path, "w") as f:
        json.dump(results, f)
    print(f"Saved results to {args.output_path}", flush=True)

    if nlls_all:
        print(f"  mean cond NLL (D-1 dims): {np.mean(nlls_all):.4f}", flush=True)
    valid_es = [v for v in energy_per_batch if v is not None]
    if valid_es:
        print(f"  mean joint Energy Score:  {np.mean(valid_es):.4f}", flush=True)
    valid_vs = [v for v in variogram_per_batch if v is not None]
    if valid_vs:
        print(f"  mean Variogram Score:     {np.mean(valid_vs):.4f}", flush=True)
    valid_crps = [v for v in crps_per_batch if v is not None]
    if valid_crps:
        print(f"  mean CRPS (per dim):      {np.mean(valid_crps, axis=0)}", flush=True)
    valid_ate = [a for a in ate_dicts_json if a is not None]
    if valid_ate:
        print(f"  mean ATE MAE:  {np.mean([a['ate_mae']  for a in valid_ate]):.4f}"
              f"  mean ATE RMSE: {np.mean([a['ate_rmse'] for a in valid_ate]):.4f}",
              flush=True)
    valid_he = [v for v in hbin_energy_per_batch if v is not None]
    if valid_he:
        counts   = np.asarray([c for c, v in zip(hbin_counts_per_batch, hbin_energy_per_batch)
                                if v is not None])
        vals     = np.asarray(valid_he)
        weighted = np.nansum(vals * counts, axis=0) / np.maximum(counts.sum(axis=0), 1)
        print(f"  horizon bins: {horizon_bins}", flush=True)
        print(f"  cond Energy per bin:      {weighted}", flush=True)
    print_tcond_summary(tcond_bins, tcond_crps_per_batch, tcond_energy_per_batch,
                        tcond_variogram_per_batch, tcond_counts_per_batch)


if __name__ == "__main__":
    main(tyro.cli(Args))
