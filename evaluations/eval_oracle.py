"""
Oracle baseline: leave-one-out — each ground-truth point is scored against the
empirical distribution of the remaining points of its row (all samples
compared against each other; deterministic, no random split). Headline and
horizon-binned ES/VS/CRPS use this LOO path with the same unbiased estimators
as the model scorers. ATE and the desc/nondesc split section still use a
50/50 split ensemble (they need an explicit samples array).

This floor shares the realized trajectory with the scored points, so it is an
unattainable lower bound, not "perfect model" performance.

Produces the same JSON schema as eval_ours.py / eval_activa.py so that
print_comparison.py treats it as just another method column. NLL and ATE
fields are absent (or nan) because they require a model.

Usage:
  python eval_oracle.py \
    --test-data-path ./data/generated/full025chuncks_mean_5000_5perscm_5inttraj_subsampled_test.joblib \
    --output-path ./evaluations/results_oracle.json \
    [--n-batches 60] [--batch-size 64] [--horizon-bins "1,34,67,100"]
"""

import sys
import os
os.environ["JAX_PLATFORMS"] = "cpu"   # oracle needs no GPU; prevents CuDNN init crash
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import jax.numpy as jnp
import numpy as np
import joblib
from dataclasses import dataclass
import tyro

from eval_common import (
    compute_basic_metrics,
    compute_es_scale,
    compute_loo_oracle_metrics,
    compute_tcond_loo_oracle,
    print_tcond_summary,
    compute_ate_from_samples,
    compute_split_crps_from_samples,
    compute_split_energy_from_samples,
    compute_split_variogram_from_samples,
    compute_split_ate_from_samples,
    ate_dict_to_json,
    parse_csv_floats,
    parse_horizon_bins,
)


@dataclass
class Args:
    test_data_path: str
    output_path: str = "./evaluations/results_oracle.json"
    n_batches: int = 60
    batch_size: int = 64
    horizon_bins: str = "0,25,50,75,100"
    # Exact-time conditional metrics. The oracle floor scores each point
    # against the OTHER realizations of the SAME time step (LOO), which needs
    # >= 3 points per (row, t) group for the unbiased estimators — smaller
    # groups are skipped, so tcond_counts cover a subset of the model metrics.
    tcond_bins: str = "0,20,40,60,80,100"


def main(args: Args) -> None:
    print(f"Loading data from {args.test_data_path} ...", flush=True)
    raw = joblib.load(args.test_data_path)
    dm_all, x_all, graphs_all, iv_all = zip(*raw)
    dm_all     = jnp.array(dm_all,     dtype=jnp.float32)
    x_all      = jnp.array(x_all,      dtype=jnp.float32)
    graphs_all = jnp.array(graphs_all, dtype=jnp.int32)
    iv_all     = jnp.array(iv_all,     dtype=jnp.float32)
    N = dm_all.shape[0]
    print(f"  N={N}, dm shape {dm_all.shape}", flush=True)

    horizon_bins = parse_horizon_bins(args.horizon_bins)
    tcond_bins = parse_horizon_bins(args.tcond_bins)
    n_batches = min(args.n_batches, N // args.batch_size)
    print(f"Evaluating {n_batches} batches ...", flush=True)

    eval_slc = slice(0, n_batches * args.batch_size)
    basic_metrics = compute_basic_metrics(dm_all[eval_slc], x_all[eval_slc])
    print(f"basic metrics: {basic_metrics}", flush=True)

    D = dm_all.shape[-1]
    # Per-dim scale: vars by std(dm), time by std(horizon). Same scale (and the
    # same horizon time coordinate) is used for global and binned metrics.
    es_scale = jnp.asarray(compute_es_scale(dm_all[eval_slc], x_all[eval_slc]))

    energy_per_batch    = []
    variogram_per_batch = []
    crps_per_batch      = []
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

    for i in range(n_batches):
        slc = slice(i * args.batch_size, (i + 1) * args.batch_size)
        dm = dm_all[slc]
        x  = x_all[slc]                                   # (B, T, D) — full x
        iv = iv_all[slc]
        gr = graphs_all[slc]
        B, T, D_ = x.shape

        x_np = np.asarray(x)

        # ---- Headline + horizon-binned metrics: leave-one-out, all points
        # of a row scored against the remaining points (no random split). ----
        try:
            loo = compute_loo_oracle_metrics(
                x_np, np.asarray(dm), horizon_bins, es_scale=np.asarray(es_scale))
            energy_per_batch.append(loo["joint_energy"])
            variogram_per_batch.append(loo["joint_variogram"])
            crps_per_batch.append(np.asarray(loo["crps_per_var"]).tolist())
            hbin_crps_per_batch.append(np.asarray(loo["hbin_cond_crps"]).tolist())
            hbin_energy_per_batch.append(np.asarray(loo["hbin_cond_energy"]).tolist())
            hbin_variogram_per_batch.append(np.asarray(loo["hbin_cond_variogram"]).tolist())
            hbin_counts_per_batch.append(np.asarray(loo["hbin_bin_counts"]).tolist())
        except Exception as e:
            print(f"  [batch {i}] LOO oracle skipped: {e}")
            energy_per_batch.append(None)
            variogram_per_batch.append(None)
            crps_per_batch.append(None)
            hbin_crps_per_batch.append(None)
            hbin_energy_per_batch.append(None)
            hbin_variogram_per_batch.append(None)
            hbin_counts_per_batch.append(None)

        # Exact-time LOO floor: same-t realizations vs. each other.
        try:
            tcm = compute_tcond_loo_oracle(
                x_np, np.asarray(dm), tcond_bins, es_scale=np.asarray(es_scale))
            tcond_crps_per_batch.append(np.asarray(tcm["tcond_crps"]).tolist())
            tcond_energy_per_batch.append(np.asarray(tcm["tcond_energy"]).tolist())
            tcond_variogram_per_batch.append(np.asarray(tcm["tcond_variogram"]).tolist())
            tcond_counts_per_batch.append(np.asarray(tcm["tcond_counts"]).tolist())
        except Exception as e:
            print(f"  [batch {i}] tcond LOO oracle skipped: {e}")
            tcond_crps_per_batch.append(None)
            tcond_energy_per_batch.append(None)
            tcond_variogram_per_batch.append(None)
            tcond_counts_per_batch.append(None)

        # ---- ATE + split metrics still need an explicit samples ensemble:
        # use a deterministic 50/50 split of time positions per row. ----
        rng = np.random.default_rng(i)
        perm = np.stack([rng.permutation(T) for _ in range(B)])  # (B, T)
        half = T // 2
        b_idx = np.arange(B)[:, None]
        samples_np = x_np[b_idx, perm[:, :half]]          # (B, half, D)
        samples_np = samples_np.transpose(1, 0, 2)        # (half, B, D)
        gt_np      = x_np[b_idx, perm[:, half:]]          # (B, T-half, D)

        samples_j = jnp.asarray(samples_np)
        gt_j      = jnp.asarray(gt_np)
        last_dm   = jnp.asarray(np.asarray(dm)[:, :, -1].max(axis=1))  # (B,) horizon origin

        try:
            ate = compute_ate_from_samples(samples_j, dm, x, iv)
            ate_dicts_json.append(ate_dict_to_json(ate))
        except Exception as e:
            print(f"  [batch {i}] ATE skipped: {e}")
            ate_dicts_json.append(None)

        try:
            for k, v in compute_split_crps_from_samples(samples_j, gt_j, iv, gr).items():
                crps_split_buf.setdefault(k, []).append(v)
        except Exception as e:
            print(f"  [batch {i}] split CRPS skipped: {e}")

        try:
            for k, v in compute_split_energy_from_samples(
                    samples_j, gt_j, iv, gr, scale=es_scale).items():
                es_split_buf.setdefault(k, []).append(v)
        except Exception as e:
            print(f"  [batch {i}] split Energy skipped: {e}")

        try:
            for k, v in compute_split_variogram_from_samples(
                    samples_j, gt_j, iv, gr, scale=es_scale, time_origin=last_dm).items():
                vs_split_buf.setdefault(k, []).append(v)
        except Exception as e:
            print(f"  [batch {i}] split Variogram skipped: {e}")

        try:
            for k, v in compute_split_ate_from_samples(samples_j, dm, x, iv, gr).items():
                ate_mae_split_buf.setdefault(k, []).append(v["ate_mae"])
                ate_rmse_split_buf.setdefault(k, []).append(v["ate_rmse"])
        except Exception as e:
            print(f"  [batch {i}] split ATE skipped: {e}")

        if (i + 1) % 10 == 0:
            print(f"  batch {i+1}/{n_batches}", flush=True)

    results = {
        "basic_metrics":       basic_metrics,
        "horizon_bins":        horizon_bins,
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
        "crps_split":          crps_split_buf,
        "energy_split":        es_split_buf,
        "variogram_split":     vs_split_buf,
        "ate_mae_split":       ate_mae_split_buf,
        "ate_rmse_split":      ate_rmse_split_buf,
    }
    with open(args.output_path, "w") as f:
        json.dump(results, f)
    print(f"Saved results to {args.output_path}", flush=True)

    valid_es = [v for v in energy_per_batch if v is not None]
    if valid_es:
        print(f"  mean joint Energy Score:    {np.mean(valid_es):.4f}", flush=True)
    valid_vs = [v for v in variogram_per_batch if v is not None]
    if valid_vs:
        print(f"  mean Variogram Score:       {np.mean(valid_vs):.4f}", flush=True)
    valid_crps = [v for v in crps_per_batch if v is not None]
    if valid_crps:
        print(f"  mean CRPS (per dim):        {np.mean(valid_crps, axis=0)}", flush=True)
    valid_ate = [a for a in ate_dicts_json if a is not None]
    if valid_ate:
        print(f"  mean ATE MAE: {np.mean([a['ate_mae'] for a in valid_ate]):.4f}"
              f"  mean ATE RMSE: {np.mean([a['ate_rmse'] for a in valid_ate]):.4f}", flush=True)
    valid_he = [v for v in hbin_energy_per_batch if v is not None]
    if valid_he:
        counts  = np.asarray([c for c, v in zip(hbin_counts_per_batch, hbin_energy_per_batch) if v is not None])
        vals    = np.asarray(valid_he)
        weighted = np.nansum(vals * counts, axis=0) / np.maximum(counts.sum(axis=0), 1)
        print(f"  horizon bins: {horizon_bins}", flush=True)
        print(f"  cond Energy per bin:        {weighted}", flush=True)
    valid_hv = [v for v in hbin_variogram_per_batch if v is not None]
    if valid_hv:
        counts  = np.asarray([c for c, v in zip(hbin_counts_per_batch, hbin_variogram_per_batch) if v is not None])
        vals    = np.asarray(valid_hv)
        weighted = np.nansum(vals * counts, axis=0) / np.maximum(counts.sum(axis=0), 1)
        print(f"  cond Variogram per bin:     {weighted}", flush=True)
    print_tcond_summary(tcond_bins, tcond_crps_per_batch, tcond_energy_per_batch,
                        tcond_variogram_per_batch, tcond_counts_per_batch)


if __name__ == "__main__":
    main(tyro.cli(Args))
