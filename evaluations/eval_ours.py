"""
Evaluate our SimpleCVAE and save results to a JSON file.

Two layers of metrics are reported:
  - Horizon-binned per-time-step conditional metrics (outlier fraction,
    conditional CRPS, conditional Energy Score) — unchanged from before.
  - Time-joint-marginal distributional metrics (NLL, CRPS, Energy Score,
    joint coverage, ATE MAE/RMSE) split three ways: over the full M-variable
    joint, over descendants of the intervened variable, and over
    non-descendants.

Usage:
  python eval_ours.py \
    --model-path ./models/delme3_best.pkl \
    --test-data-path ./data/generated/full025chuncks_mean_5000_5perscm_5inttraj_subsampled_test.joblib \
    --output-path ./results_ours.json \
    [--n-batches 50] [--batch-size 64] [--samples-from-prior 20] [--ate-samples 50] \
    [--horizon-bins "1,10,30,80,100"] [--quantiles "0.5,0.8,0.9"]
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import jax
import jax.numpy as jnp
import numpy as np
import joblib
from dataclasses import dataclass
import tyro

from eval_common import (
    compute_basic_metrics,
    compute_es_scale,
    compute_nll_from_dist,
    compute_joint_coverage_from_dist,
    compute_crps_from_samples,
    compute_energy_score_from_samples,
    compute_variogram_score_from_samples,
    compute_horizon_binned_metrics_from_samples,
    compute_tcond_metrics_from_dist,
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
    output_path: str = "./results_ours.json"
    n_batches: int = 100_000  # default: evaluate full dataset
    batch_size: int = 512
    samples_from_prior: int = 2
    ate_samples: int = 50
    horizon_bins: str = "0,25,50,75,100"
    # Exact-time conditional metrics: bin edges and per-t conditional samples.
    tcond_bins: str = "0,20,40,60,80,100"
    tcond_samples: int = 50
    quantiles: str = "0.5,0.9,0.95"


def _split_mean(buf: dict) -> dict:
    out = {}
    for k, vs in buf.items():
        clean = [v for v in vs if v is not None and not (isinstance(v, float) and np.isnan(v))]
        out[k] = float(np.mean(clean)) if clean else float("nan")
    return out


def main(args: Args) -> None:
    print(f"Loading model from {args.model_path} ...", flush=True)
    from utils import load_model_state, compute_ate_evaluation
    model, state = load_model_state(args.model_path)

    print(f"Loading data from {args.test_data_path} ...", flush=True)
    raw = joblib.load(args.test_data_path)
    dm_all, x_all, graphs_all, iv_all = zip(*raw)
    dm_all     = jnp.array(dm_all,     dtype=jnp.float32)
    x_all      = jnp.array(x_all,      dtype=jnp.float32)
    iv_all     = jnp.array(iv_all,     dtype=jnp.float32)
    graphs_all = jnp.array(graphs_all, dtype=jnp.int32)
    N = dm_all.shape[0]
    print(f"  N={N}, dm shape {dm_all.shape}, graphs shape {graphs_all.shape}",
          flush=True)

    horizon_bins = parse_horizon_bins(args.horizon_bins)
    tcond_bins = parse_horizon_bins(args.tcond_bins)
    quantiles_list = parse_csv_floats(args.quantiles)
    quantiles = jnp.array(quantiles_list, dtype=jnp.float32)

    rng = jax.random.PRNGKey(0)
    nlls, ates, true_ates = [], [], []
    # joint_coverage_per_batch = []   # coverage-with-quantiles disabled
    crps_per_batch = []
    energy_per_batch = []
    variogram_per_batch = []
    # hbin_outlier_per_batch = []   # coverage-with-quantiles disabled
    hbin_crps_per_batch   = []
    hbin_energy_per_batch    = []
    hbin_variogram_per_batch = []
    hbin_counts_per_batch    = []
    tcond_crps_per_batch      = []
    tcond_energy_per_batch    = []
    tcond_variogram_per_batch = []
    tcond_counts_per_batch    = []
    ate_dicts_json = []
    # Split buffers: dict split_name -> list of per-batch scalars / arrays.
    nll_split_buf, crps_split_buf, es_split_buf, vs_split_buf = {}, {}, {}, {}
    # cov_split_buf — coverage-with-quantiles disabled
    ate_mae_split_buf, ate_rmse_split_buf = {}, {}

    n_batches = min(args.n_batches, N // args.batch_size)
    print(f"Evaluating {n_batches} batches ...", flush=True)

    eval_slc = slice(0, n_batches * args.batch_size)
    basic_metrics = compute_basic_metrics(dm_all[eval_slc], x_all[eval_slc])
    print(f"basic metrics: {basic_metrics}", flush=True)

    D = dm_all.shape[-1]
    # Per-dim scale: vars by std(dm), time by std(horizon). Same scale (and the
    # same horizon time coordinate) is used for global and binned metrics.
    es_scale = compute_es_scale(dm_all[eval_slc], x_all[eval_slc])  # (D,)

    for i in range(n_batches):
        slc = slice(i * args.batch_size, (i + 1) * args.batch_size)
        dm = dm_all[slc]; x = x_all[slc]; iv = iv_all[slc]; gr = graphs_all[slc]
        last_dm = jnp.asarray(np.asarray(dm)[:, :, -1].max(axis=1))  # (B,) horizon origin
        (rng, inf_key, drop_key, sample_key, ate_key,
         hbin_key) = jax.random.split(rng, 6)
        try:
            decoded_dist, _ = model.apply(
                {"params": state.params},
                dm=dm,
                intervention_vector=iv,
                rng=inf_key,
                samples_from_prior=args.samples_from_prior,
                method="inference",
                rngs={"dropout": drop_key},
            )
            nll = compute_nll_from_dist(decoded_dist, x)
            samples = decoded_dist.sample(seed=sample_key,
                                          sample_shape=(args.ate_samples,))
            # ATE = predicted interventional mean minus observational mean (the
            # same estimand as true_ates = mean(x) - mean(dm) below).
            ate = float(jnp.mean(samples[..., :-1])) - float(jnp.mean(dm[..., :-1]))
            nlls.append(nll)
            ates.append(ate)

            try:
                crps = compute_crps_from_samples(samples, x)
                crps_per_batch.append(np.asarray(crps).tolist())
            except Exception as e:
                print(f"  [batch {i}] CRPS skipped: {e}")
                crps_per_batch.append(None)

            try:
                es = compute_energy_score_from_samples(
                    samples, x, scale=es_scale, time_origin=last_dm)
                energy_per_batch.append(es)
            except Exception as e:
                print(f"  [batch {i}] Energy Score skipped: {e}")
                energy_per_batch.append(None)

            try:
                vs = compute_variogram_score_from_samples(
                    samples, x, scale=es_scale, time_origin=last_dm)
                variogram_per_batch.append(vs)
            except Exception as e:
                print(f"  [batch {i}] Variogram Score skipped: {e}")
                variogram_per_batch.append(None)

            try:
                hbin = compute_horizon_binned_metrics_from_samples(
                    samples, dm, x, horizon_bins, es_scale=es_scale)
                # hbin_outlier_per_batch.append(np.asarray(hbin["outlier_fractions"]).tolist())
                hbin_crps_per_batch.append(np.asarray(hbin["cond_crps"]).tolist())
                hbin_energy_per_batch.append(np.asarray(hbin["cond_energy"]).tolist())
                hbin_variogram_per_batch.append(np.asarray(hbin["cond_variogram"]).tolist())
                hbin_counts_per_batch.append(np.asarray(hbin["bin_counts"]).tolist())
            except Exception as e:
                print(f"  [batch {i}] horizon-binned metrics skipped: {e}")
                hbin_crps_per_batch.append(None)
                hbin_energy_per_batch.append(None)
                hbin_variogram_per_batch.append(None)
                hbin_counts_per_batch.append(None)

            # Exact-time conditional metrics (analytic p(X|t) per observed t).
            try:
                rng, tcond_key = jax.random.split(rng)
                tc = compute_tcond_metrics_from_dist(
                    decoded_dist, dm, x, tcond_bins, tcond_key,
                    n_samples=args.tcond_samples, es_scale=es_scale)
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

            # try:
            #     jc = compute_joint_coverage_from_dist(decoded_dist, x, quantiles, rng=joint_key)
            #     joint_coverage_per_batch.append(np.asarray(jc).tolist())
            # except Exception as e:
            #     print(f"  [batch {i}] joint coverage skipped: {e}")
            #     joint_coverage_per_batch.append(None)

            # ------- 3-way split metrics on the time joint marginal -------
            try:
                nll_s = compute_split_nll_from_dist(decoded_dist, x, iv, gr)
                for k, v in nll_s.items():
                    nll_split_buf.setdefault(k, []).append(v)
            except Exception as e:
                print(f"  [batch {i}] split NLL skipped: {e}")

            try:
                crps_s = compute_split_crps_from_samples(samples, x, iv, gr)
                for k, v in crps_s.items():
                    crps_split_buf.setdefault(k, []).append(v)
            except Exception as e:
                print(f"  [batch {i}] split CRPS skipped: {e}")

            try:
                es_s = compute_split_energy_from_samples(
                    samples, x, iv, gr, scale=es_scale)
                for k, v in es_s.items():
                    es_split_buf.setdefault(k, []).append(v)
            except Exception as e:
                print(f"  [batch {i}] split Energy skipped: {e}")

            try:
                vs_s = compute_split_variogram_from_samples(
                    samples, x, iv, gr, scale=es_scale, time_origin=last_dm)
                for k, v in vs_s.items():
                    vs_split_buf.setdefault(k, []).append(v)
            except Exception as e:
                print(f"  [batch {i}] split Variogram skipped: {e}")

            # try:
            #     cov_s = compute_split_joint_coverage_from_dist(
            #         decoded_dist, x, iv, gr, quantiles, rng=cov_split_key)
            #     for k, v in cov_s.items():
            #         cov_split_buf.setdefault(k, []).append(v)
            # except Exception as e:
            #     print(f"  [batch {i}] split coverage skipped: {e}")

            try:
                ate_s = compute_split_ate_from_samples(samples, dm, x, iv, gr)
                for k, v in ate_s.items():
                    ate_mae_split_buf.setdefault(k, []).append(v["ate_mae"])
                    ate_rmse_split_buf.setdefault(k, []).append(v["ate_rmse"])
            except Exception as e:
                print(f"  [batch {i}] split ATE skipped: {e}")

            try:
                ate_full = compute_ate_evaluation(model, state.params, dm, x, iv, ate_key)
                ate_dicts_json.append(ate_dict_to_json(ate_full))
            except Exception as e:
                print(f"  [batch {i}] ATE eval skipped: {e}")
                ate_dicts_json.append(None)

            # ------- Oracle baseline (split x vs x) -------
        except Exception as e:
            print(f"  [batch {i}] failed: {e}")
        # Pad every per-batch list to length i+1 so a failed (or partially
        # failed) batch leaves an explicit nan/None instead of silently
        # desynchronizing the lists from true_ates.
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
        true_ates.append(float(jnp.mean(x[..., :-1])) - float(jnp.mean(dm[..., :-1])))
        if (i + 1) % 10 == 0:
            print(f"  batch {i+1}/{n_batches}", flush=True)

    results = {
        "nlls": nlls,
        "ates": ates,
        "true_ates": true_ates,
        "basic_metrics": basic_metrics,
        "horizon_bins": horizon_bins,
        "quantiles": quantiles_list,
        # "joint_coverage": joint_coverage_per_batch,            # coverage-with-quantiles disabled
        "crps_per_var": crps_per_batch,
        "energy_score": energy_per_batch,
        "variogram_score": variogram_per_batch,
        # "hbin_outlier_fractions": hbin_outlier_per_batch,      # coverage-with-quantiles disabled
        "hbin_cond_crps":         hbin_crps_per_batch,
        "hbin_cond_energy":       hbin_energy_per_batch,
        "hbin_cond_variogram":    hbin_variogram_per_batch,
        "hbin_counts":            hbin_counts_per_batch,
        "tcond_bins":             tcond_bins,
        "tcond_crps":             tcond_crps_per_batch,
        "tcond_energy":           tcond_energy_per_batch,
        "tcond_variogram":        tcond_variogram_per_batch,
        "tcond_counts":           tcond_counts_per_batch,
        "ate_full": ate_dicts_json,
        "ate_method": "closed_form",
        # Time-joint-marginal split metrics (full / desc / nondesc).
        "splits":               ["full", "desc", "nondesc"],
        "nll_split":            nll_split_buf,
        "crps_split":           crps_split_buf,
        "energy_split":         es_split_buf,
        "variogram_split":      vs_split_buf,
        # "joint_coverage_split": cov_split_buf,                 # coverage-with-quantiles disabled
        "ate_mae_split":        ate_mae_split_buf,
        "ate_rmse_split":       ate_rmse_split_buf,
    }
    with open(args.output_path, "w") as f:
        json.dump(results, f)
    print(f"Saved results to {args.output_path}", flush=True)
    n_failed = int(np.sum(np.isnan(np.asarray(nlls, dtype=np.float64))))
    if n_failed:
        print(f"  WARNING: {n_failed}/{len(nlls)} batches failed (nan-padded)", flush=True)
    print(f"  mean NLL: {np.nanmean(nlls):.4f}  mean ATE: {np.nanmean(ates):.4f}", flush=True)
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
        counts = np.asarray([c for c, v in zip(hbin_counts_per_batch, hbin_crps_per_batch) if v is not None])  # (b, B)
        vals   = np.asarray(valid_hcrps)  # (b, B, M)
        weighted = np.nansum(vals * counts[..., None], axis=0) / np.maximum(counts.sum(axis=0)[:, None], 1)
        print(f"  mean conditional CRPS per horizon-bin (B × M):\n{weighted}", flush=True)
    valid_ate = [a for a in ate_dicts_json if a is not None]
    if valid_ate:
        print(f"  mean ATE MAE: {np.mean([a['ate_mae'] for a in valid_ate]):.4f}"
              f"  mean ATE RMSE: {np.mean([a['ate_rmse'] for a in valid_ate]):.4f}", flush=True)
    print_tcond_summary(tcond_bins, tcond_crps_per_batch, tcond_energy_per_batch,
                        tcond_variogram_per_batch, tcond_counts_per_batch)

    def _print_split(name, buf, fmt=".4f"):
        m = _split_mean(buf)
        print(f"  {name:<22}  full={m.get('full', float('nan')):{fmt}}  "
              f"desc={m.get('desc', float('nan')):{fmt}}  "
              f"nondesc={m.get('nondesc', float('nan')):{fmt}}", flush=True)

    print("  -- time-joint-marginal splits --", flush=True)
    _print_split("split NLL",          nll_split_buf)
    _print_split("split CRPS",         crps_split_buf)
    _print_split("split Energy Score", es_split_buf)
    _print_split("split Variogram",    vs_split_buf)
    _print_split("split ATE MAE",      ate_mae_split_buf)
    _print_split("split ATE RMSE",     ate_rmse_split_buf)


if __name__ == "__main__":
    main(tyro.cli(Args))
