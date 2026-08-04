"""
Print a comparison table from evaluation JSON files.

Usage:
  python print_comparison.py results_ours.json results_activa.json \
    [--labels "Our SimpleCVAE" ACTIVA]
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import List
import tyro


@dataclass
class Args:
    result_files: List[str]
    labels: List[str] = field(default_factory=list)


def _mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def _mean_ci(xs, z=1.96):
    """Return (mean, ci_half) from per-batch scalars using CLT."""
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not xs:
        return None, None
    n = len(xs)
    mean = float(np.mean(xs))
    ci = float(z * np.std(xs, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return mean, ci


def _batch_ci(val_lst, z=1.96):
    """Per-batch std CI for array-valued metrics (same shape as metric)."""
    valid = [np.asarray(v, dtype=np.float64) for v in val_lst if v is not None]
    if len(valid) < 2:
        return None
    stacked = np.stack(valid, axis=0)
    return z * np.nanstd(stacked, ddof=1, axis=0) / np.sqrt(len(valid))


def _ci_row(label, ci_per_ds, col_w):
    row = f"{label:<32}"
    for ci in ci_per_ds:
        if ci is None or (isinstance(ci, float) and np.isnan(ci)):
            row += f"{'nan':>{col_w}}"
        else:
            row += f"{'±'+f'{ci:.4f}':>{col_w}}"
    return row


def _check_same_eval_data(datasets, labels):
    """Warn loudly if the result files were not produced on the same test data.

    Each eval script stores `basic_metrics` (mean/var of dm and x over the
    evaluated slice) — a fingerprint of the dataset actually used. If a stage
    of the comparison job crashes, the stale JSON from a previous run (possibly
    a different dataset) silently survives on disk; this catches that.
    """
    ref_label, ref = None, None
    mismatched = []
    for lbl, d in zip(labels, datasets):
        bm = d.get("basic_metrics")
        if not bm:
            mismatched.append((lbl, "no basic_metrics stored"))
            continue
        if ref is None:
            ref_label, ref = lbl, bm
            continue
        for key in ("dm_mean", "dm_var", "x_mean", "x_var"):
            a, b = ref.get(key), bm.get(key)
            if a is None or b is None:
                continue
            if abs(a - b) > 1e-4 * max(abs(a), abs(b), 1e-12):
                mismatched.append(
                    (lbl, f"{key}={b:.6f} differs from {ref_label}'s {a:.6f}"))
                break
    if mismatched:
        bar = "!" * 78
        print(bar)
        print("WARNING: RESULT FILES WERE NOT PRODUCED ON THE SAME TEST DATA")
        print("The dataset fingerprints (basic_metrics) disagree — most likely a stale")
        print("results_*.json from an earlier run (e.g. a crashed eval stage) is being")
        print("mixed in. The comparison below is NOT valid across methods.")
        for lbl, why in mismatched:
            print(f"  - {lbl}: {why}")
        print(bar)
        print()


def main(args: Args) -> None:
    datasets = []
    for path in args.result_files:
        with open(path) as f:
            datasets.append(json.load(f))

    labels = args.labels or args.result_files

    _check_same_eval_data(datasets, labels)

    col_w = max(16, max(len(l) for l in labels) + 2)
    header = f"{'Metric':<32}" + "".join(f"{l:>{col_w}}" for l in labels)
    print("=" * len(header))
    print("COMPARISON RESULTS")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    # NLL — show whenever at least one method has values; others get nan.
    # Failed batches are nan-padded by the eval scripts; use nan-aware stats
    # and surface the failure count instead of silently averaging a subset.
    nlls = [d.get("nlls", []) for d in datasets]
    for lbl, n in zip(labels, nlls):
        n_failed = int(np.sum(np.isnan(np.asarray(n, dtype=np.float64)))) if n else 0
        if n_failed:
            print(f"WARNING: {lbl}: {n_failed}/{len(n)} eval batches failed "
                  f"(nan-padded) — its metrics cover a subset of the data.")
    if any(nlls):
        row = f"{'Mean NLL (lower=better)':<32}"
        row += "".join(
            f"{np.nanmean(n):>{col_w}.4f}" if n else f"{'nan':>{col_w}}"
            for n in nlls)
        print(row)
        row = f"{'Std NLL':<32}"
        row += "".join(
            f"{np.nanstd(n):>{col_w}.4f}" if n else f"{'nan':>{col_w}}"
            for n in nlls)
        print(row)

    # Legacy grand-mean ATE. Each file is scored against its OWN true_ates
    # (they only agree across files if the eval data matches — see the
    # fingerprint warning above). Files without `ates` (e.g. oracle) get nan
    # instead of suppressing the rows for everyone.
    ates      = [d.get("ates", []) for d in datasets]
    true_ates = [d.get("true_ates", []) for d in datasets]
    if any(a and t for a, t in zip(ates, true_ates)):
        def _fmt(v):
            return f"{v:>{col_w}.4f}" if v is not None else f"{'nan':>{col_w}}"
        true_means = [float(np.nanmean(t)) if t else None for t in true_ates]
        pred_means = [float(np.nanmean(a)) if a else None for a in ates]
        print(f"{'True mean ATE':<32}" + "".join(_fmt(t) for t in true_means))
        print(f"{'Predicted mean ATE':<32}" + "".join(_fmt(p) for p in pred_means))
        errs = [abs(p - t) if p is not None and t is not None else None
                for p, t in zip(pred_means, true_means)]
        print(f"{'ATE abs error':<32}" + "".join(_fmt(e) for e in errs))

    # Rich ATE: MAE / bias / RMSE
    ate_full_lists = [d.get("ate_full", []) or [] for d in datasets]
    if any(ate_full_lists):
        maes = [_mean_or_none([a.get("ate_mae") for a in lst if a]) for lst in ate_full_lists]
        biases = [_mean_or_none([a.get("ate_bias") for a in lst if a]) for lst in ate_full_lists]
        rmses = [_mean_or_none([a.get("ate_rmse") for a in lst if a]) for lst in ate_full_lists]
        if any(m is not None for m in maes):
            row = f"{'ATE MAE (per-row,var)':<32}"
            row += "".join(f"{(m if m is not None else float('nan')):>{col_w}.4f}" for m in maes)
            print(row)
        if any(b is not None for b in biases):
            row = f"{'ATE |bias| (batch-mean)':<32}"
            row += "".join(f"{(b if b is not None else float('nan')):>{col_w}.4f}" for b in biases)
            print(row)
        if any(r is not None for r in rmses):
            row = f"{'ATE RMSE (per-var)':<32}"
            row += "".join(f"{(r if r is not None else float('nan')):>{col_w}.4f}" for r in rmses)
            print(row)

        # Per-variable predicted vs true ATE — average across batches
        n_vars_per = []
        for lst in ate_full_lists:
            valid = [a for a in lst if a and a.get("ate_pred_mean") is not None]
            n_vars_per.append(len(valid[0]["ate_pred_mean"]) if valid else 0)
        n_vars = max(n_vars_per) if n_vars_per else 0
        if n_vars > 0:
            print("-" * len(header))
            for j in range(n_vars):
                trues = [_mean_or_none([a["ate_true_mean"][j] for a in lst if a]) for lst in ate_full_lists]
                preds = [_mean_or_none([a["ate_pred_mean"][j] for a in lst if a]) for lst in ate_full_lists]
                row = f"{f'  var {j} true ATE':<32}"
                row += "".join(f"{(t if t is not None else float('nan')):>{col_w}.4f}" for t in trues)
                print(row)
                row = f"{f'  var {j} pred ATE':<32}"
                row += "".join(f"{(p if p is not None else float('nan')):>{col_w}.4f}" for p in preds)
                print(row)

    # Horizon-binned outlier fraction per (quantile, horizon-bin), weighted
    # across batches by per-bin sample count.
    quantiles  = datasets[0].get("quantiles") or []
    hbin_edges = datasets[0].get("horizon_bins") or []
    bin_labels = [f"[{lo:.0f},{hi:.0f})" for lo, hi in hbin_edges]
    hout_lists   = [d.get("hbin_outlier_fractions", []) or [] for d in datasets]
    hcount_lists = [d.get("hbin_counts",            []) or [] for d in datasets]

    def _weighted_mean(val_lst, count_lst, val_extra_axes: int = 0):
        """Stack per-batch arrays and weight-average by per-bin counts.
        val_lst items are arrays whose *last `val_extra_axes`-from-right* axes
        broadcast with counts (shape (B,)). Returns per-bin mean.
        """
        valid = [(v, c) for v, c in zip(val_lst, count_lst) if v is not None and c is not None]
        if not valid:
            return None
        vals   = np.asarray([v for v, _ in valid], dtype=np.float64)  # (b, ..., B) or (b, B, ...)
        counts = np.asarray([c for _, c in valid], dtype=np.float64)  # (b, B)
        if val_extra_axes == 0:
            # vals shape (b, B)
            num = np.nansum(vals * counts, axis=0)
            den = np.maximum(counts.sum(axis=0), 1)
            return num / den
        # vals shape (b, Q, B) for Q×B, or (b, B, M) for B×M
        # We support two layouts: outliers (Q,B) → counts broadcast over Q;
        # cond_crps (B,M) → counts broadcast over M.
        if vals.ndim == 3 and vals.shape[2] == counts.shape[1]:
            # (b, Q, B) with counts (b, B): broadcast counts to (b, 1, B)
            num = np.nansum(vals * counts[:, None, :], axis=0)
            den = np.maximum(counts.sum(axis=0)[None, :], 1)
            return num / den
        if vals.ndim == 3 and vals.shape[1] == counts.shape[1]:
            # (b, B, M) with counts (b, B): broadcast counts to (b, B, 1)
            num = np.nansum(vals * counts[:, :, None], axis=0)
            den = np.maximum(counts.sum(axis=0)[:, None], 1)
            return num / den
        return None

    means_per_ds = [_weighted_mean(v, c, val_extra_axes=1)
                    for v, c in zip(hout_lists, hcount_lists)]
    if any(m is not None for m in means_per_ds) and quantiles and bin_labels:
        print("-" * len(header))
        for qi, q in enumerate(quantiles):
            for bi, lbl in enumerate(bin_labels):
                row = f"{f'  outlier q={q:.2f} h={lbl}':<32}"
                for m in means_per_ds:
                    if m is None or qi >= m.shape[0] or bi >= m.shape[1]:
                        row += f"{'nan':>{col_w}}"
                    else:
                        row += f"{m[qi, bi]:>{col_w}.4f}"
                print(row)

    # Joint coverage (HPD, no time conditioning)
    jc_lists = [d.get("joint_coverage", []) or [] for d in datasets]
    if any(jc_lists) and quantiles:
        print("-" * len(header))
        means_per_ds = []
        for lst in jc_lists:
            valid = [np.asarray(b) for b in lst if b is not None]
            if valid:
                means_per_ds.append(np.nanmean(np.stack(valid, axis=0), axis=0))  # (Q,)
            else:
                means_per_ds.append(None)
        for qi, q in enumerate(quantiles):
            row = f"{f'  joint cov (exp={q:.2f}) q={q:.2f}':<32}"
            for m in means_per_ds:
                if m is None or qi >= len(m):
                    row += f"{'nan':>{col_w}}"
                else:
                    row += f"{m[qi]:>{col_w}.4f}"
            print(row)

    # Joint Energy Score (standardized, scalar per batch)
    es_lists = [d.get("energy_score", []) or [] for d in datasets]
    if any(es_lists):
        print("-" * len(header))
        means_cis = [_mean_ci(lst) for lst in es_lists]
        row = f"{'Joint Energy Score (std.)':<32}"
        row += "".join(f"{(m if m is not None else float('nan')):>{col_w}.4f}" for m, _ in means_cis)
        print(row)
        print(_ci_row("  ± 95% CI", [ci for _, ci in means_cis], col_w))

    # Variogram Score (standardized, scalar per batch)
    vs_lists = [d.get("variogram_score", []) or [] for d in datasets]
    if any(vs_lists):
        means_cis = [_mean_ci(lst) for lst in vs_lists]
        row = f"{'Variogram Score (std.)':<32}"
        row += "".join(f"{(m if m is not None else float('nan')):>{col_w}.4f}" for m, _ in means_cis)
        print(row)
        print(_ci_row("  ± 95% CI", [ci for _, ci in means_cis], col_w))


    # Joint CRPS (per-dim including time)
    crps_lists = [d.get("crps_per_var", []) or [] for d in datasets]
    if any(crps_lists):
        means_per_ds = []
        cis_per_ds = []
        for lst in crps_lists:
            valid = [np.asarray(b) for b in lst if b is not None]
            means_per_ds.append(np.nanmean(np.stack(valid, axis=0), axis=0) if valid else None)
            cis_per_ds.append(_batch_ci(lst))
        D = max((len(m) for m in means_per_ds if m is not None), default=0)
        if D > 0:
            for j in range(D):
                lbl = f"  joint CRPS dim {j}" + (" (time)" if j == D - 1 else "")
                row = f"{lbl:<32}"
                for m in means_per_ds:
                    if m is None or j >= len(m):
                        row += f"{'nan':>{col_w}}"
                    else:
                        row += f"{m[j]:>{col_w}.4f}"
                print(row)
                ci_vals = [ci[j] if ci is not None and j < len(ci) else None for ci in cis_per_ds]
                print(_ci_row("    ± 95% CI", ci_vals, col_w))

    # Horizon-binned conditional Energy Score per bin (sample-weighted)
    hen_lists = [d.get("hbin_cond_energy", []) or [] for d in datasets]
    means_per_ds = [_weighted_mean(v, c, val_extra_axes=0)
                    for v, c in zip(hen_lists, hcount_lists)]
    cis_per_ds_hen = [_batch_ci(lst) for lst in hen_lists]
    if any(m is not None for m in means_per_ds) and bin_labels:
        print("-" * len(header))
        for bi, lbl in enumerate(bin_labels):
            row = f"{f'  cond Energy Score h={lbl}':<32}"
            for m in means_per_ds:
                if m is None or bi >= len(m):
                    row += f"{'nan':>{col_w}}"
                else:
                    row += f"{m[bi]:>{col_w}.4f}"
            print(row)
            ci_vals = [ci[bi] if ci is not None and bi < len(ci) else None for ci in cis_per_ds_hen]
            print(_ci_row("    ± 95% CI", ci_vals, col_w))

    # Horizon-binned conditional Variogram Score per bin (sample-weighted)
    hvs_lists = [d.get("hbin_cond_variogram", []) or [] for d in datasets]
    means_per_ds = [_weighted_mean(v, c, val_extra_axes=0)
                    for v, c in zip(hvs_lists, hcount_lists)]
    cis_per_ds_hvs = [_batch_ci(lst) for lst in hvs_lists]
    if any(m is not None for m in means_per_ds) and bin_labels:
        for bi, lbl in enumerate(bin_labels):
            row = f"{f'  cond Variogram h={lbl}':<32}"
            for m in means_per_ds:
                if m is None or bi >= len(m):
                    row += f"{'nan':>{col_w}}"
                else:
                    row += f"{m[bi]:>{col_w}.4f}"
            print(row)
            ci_vals = [ci[bi] if ci is not None and bi < len(ci) else None for ci in cis_per_ds_hvs]
            print(_ci_row("    ± 95% CI", ci_vals, col_w))

    # Horizon-binned conditional CRPS per (bin, var), sample-weighted
    hcrps_lists = [d.get("hbin_cond_crps", []) or [] for d in datasets]
    means_per_ds = [_weighted_mean(v, c, val_extra_axes=1)
                    for v, c in zip(hcrps_lists, hcount_lists)]
    cis_per_ds_hcrps = [_batch_ci(lst) for lst in hcrps_lists]
    if any(m is not None for m in means_per_ds) and bin_labels:
        M = max(
            (m.shape[1] for m in means_per_ds if m is not None and m.ndim == 2),
            default=0,
        )
        if M > 0:
            for bi, lbl in enumerate(bin_labels):
                for j in range(M):
                    row = f"{f'  cond CRPS h={lbl} var {j}':<32}"
                    for m in means_per_ds:
                        if (m is None or bi >= m.shape[0] or j >= m.shape[1]):
                            row += f"{'nan':>{col_w}}"
                        else:
                            row += f"{m[bi, j]:>{col_w}.4f}"
                    print(row)
                    ci_vals = [ci[bi, j] if ci is not None and ci.ndim == 2
                                and bi < ci.shape[0] and j < ci.shape[1] else None
                               for ci in cis_per_ds_hcrps]
                    print(_ci_row("    ± 95% CI", ci_vals, col_w))

    # Bin sample counts (helpful when interpreting the above)
    if bin_labels:
        print("-" * len(header))
        for bi, lbl in enumerate(bin_labels):
            row = f"{f'  bin samples h={lbl}':<32}"
            for hc in hcount_lists:
                valid = [np.asarray(c) for c in hc if c is not None]
                if valid:
                    tot_arr = np.sum(np.stack(valid, axis=0), axis=0)
                    if bi < len(tot_arr):
                        row += f"{int(tot_arr[bi]):>{col_w}d}"
                    else:
                        row += f"{'nan':>{col_w}}"
                else:
                    row += f"{'nan':>{col_w}}"
            print(row)

    # ----- Exact-time conditional metrics (analytic p(X|t) per observed t) -----
    tcond_edges = datasets[0].get("tcond_bins") or []
    tcond_labels = [f"[{lo:.0f},{hi:.0f})" for lo, hi in tcond_edges]
    tcount_lists = [d.get("tcond_counts", []) or [] for d in datasets]

    ten_lists = [d.get("tcond_energy", []) or [] for d in datasets]
    means_per_ds = [_weighted_mean(v, c, val_extra_axes=0)
                    for v, c in zip(ten_lists, tcount_lists)]
    cis_per_ds_ten = [_batch_ci(lst) for lst in ten_lists]
    if any(m is not None for m in means_per_ds) and tcond_labels:
        print("-" * len(header))
        print("Exact-time conditional metrics (p(X|t) conditioned analytically per observed t)")
        for bi, lbl in enumerate(tcond_labels):
            row = f"{f'  tcond Energy Score h={lbl}':<32}"
            for m in means_per_ds:
                if m is None or bi >= len(m):
                    row += f"{'nan':>{col_w}}"
                else:
                    row += f"{m[bi]:>{col_w}.4f}"
            print(row)
            ci_vals = [ci[bi] if ci is not None and bi < len(ci) else None
                       for ci in cis_per_ds_ten]
            print(_ci_row("    ± 95% CI", ci_vals, col_w))

        tvs_lists = [d.get("tcond_variogram", []) or [] for d in datasets]
        means_per_ds = [_weighted_mean(v, c, val_extra_axes=0)
                        for v, c in zip(tvs_lists, tcount_lists)]
        cis_per_ds_tvs = [_batch_ci(lst) for lst in tvs_lists]
        for bi, lbl in enumerate(tcond_labels):
            row = f"{f'  tcond Variogram h={lbl}':<32}"
            for m in means_per_ds:
                if m is None or bi >= len(m):
                    row += f"{'nan':>{col_w}}"
                else:
                    row += f"{m[bi]:>{col_w}.4f}"
            print(row)
            ci_vals = [ci[bi] if ci is not None and bi < len(ci) else None
                       for ci in cis_per_ds_tvs]
            print(_ci_row("    ± 95% CI", ci_vals, col_w))

        tcrps_lists = [d.get("tcond_crps", []) or [] for d in datasets]
        means_per_ds = [_weighted_mean(v, c, val_extra_axes=1)
                        for v, c in zip(tcrps_lists, tcount_lists)]
        cis_per_ds_tcrps = [_batch_ci(lst) for lst in tcrps_lists]
        M = max((m.shape[1] for m in means_per_ds
                 if m is not None and m.ndim == 2), default=0)
        for bi, lbl in enumerate(tcond_labels):
            for j in range(M):
                row = f"{f'  tcond CRPS h={lbl} var {j}':<32}"
                for m in means_per_ds:
                    if m is None or bi >= m.shape[0] or j >= m.shape[1]:
                        row += f"{'nan':>{col_w}}"
                    else:
                        row += f"{m[bi, j]:>{col_w}.4f}"
                print(row)
                ci_vals = [ci[bi, j] if ci is not None and ci.ndim == 2
                            and bi < ci.shape[0] and j < ci.shape[1] else None
                           for ci in cis_per_ds_tcrps]
                print(_ci_row("    ± 95% CI", ci_vals, col_w))

        for bi, lbl in enumerate(tcond_labels):
            row = f"{f'  tcond points h={lbl}':<32}"
            for tc in tcount_lists:
                valid = [np.asarray(c) for c in tc if c is not None]
                if valid and bi < len(valid[0]):
                    row += f"{int(np.sum(np.stack(valid, axis=0), axis=0)[bi]):>{col_w}d}"
                else:
                    row += f"{'nan':>{col_w}}"
            print(row)

    # ----- Time-joint-marginal 3-way splits (full / desc / nondesc) -----
    SPLITS = ("full", "desc", "nondesc")

    def _split_metric_means_cis(key):
        """Return (means, cis) — each a list[{split: val}] across datasets."""
        means_out, cis_out = [], []
        for d in datasets:
            buf = d.get(key) or {}
            means_row, cis_row = {}, {}
            for s in SPLITS:
                vs = [v for v in (buf.get(s) or []) if v is not None]
                if vs:
                    n = len(vs)
                    means_row[s] = float(np.mean(vs))
                    cis_row[s] = float(1.96 * np.std(vs, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
                else:
                    means_row[s] = None
                    cis_row[s] = None
            means_out.append(means_row)
            cis_out.append(cis_row)
        return means_out, cis_out

    has_splits = any((d.get("nll_split") or d.get("crps_split")
                       or d.get("energy_split") or d.get("ate_mae_split"))
                     for d in datasets)
    if has_splits:
        print("-" * len(header))
        print("Time-joint-marginal splits (full / desc of intervened / non-desc)")
        for label, key in (
            ("split NLL",          "nll_split"),
            ("split CRPS",         "crps_split"),
            ("split Energy",       "energy_split"),
            ("split Variogram",    "variogram_split"),
            ("split ATE MAE",      "ate_mae_split"),
            ("split ATE RMSE",     "ate_rmse_split"),
        ):
            per_ds_means, per_ds_cis = _split_metric_means_cis(key)
            if not any(any(v is not None for v in r.values()) for r in per_ds_means):
                continue
            for s in SPLITS:
                row = f"{f'  {label} [{s}]':<32}"
                for r in per_ds_means:
                    v = r.get(s)
                    row += (f"{v:>{col_w}.4f}" if v is not None else f"{'nan':>{col_w}}")
                print(row)
                print(_ci_row("    ± 95% CI", [r.get(s) for r in per_ds_cis], col_w))

        # Split joint coverage: per-quantile per-split rows.
        cov_lists = [d.get("joint_coverage_split") or {} for d in datasets]
        if any(cov_lists) and quantiles:
            print("-" * len(header))
            for s in SPLITS:
                # per-dataset average across batches → (Q,)
                per_ds = []
                for buf in cov_lists:
                    vs = [np.asarray(b) for b in (buf.get(s) or []) if b is not None]
                    per_ds.append(np.nanmean(np.stack(vs, axis=0), axis=0) if vs else None)
                for qi, q in enumerate(quantiles):
                    row = f"{f'  split cov [{s}] q={q:.2f}':<32}"
                    for m in per_ds:
                        if m is None or qi >= len(m):
                            row += f"{'nan':>{col_w}}"
                        else:
                            row += f"{m[qi]:>{col_w}.4f}"
                    print(row)

    # Basic dataset stats
    bms = [d.get("basic_metrics") for d in datasets]
    if any(bms):
        print("-" * len(header))
        for k in ("dm_mean", "dm_var", "x_mean", "x_var"):
            row = f"{k:<32}"
            for bm in bms:
                v = bm.get(k) if bm else None
                row += f"{(v if v is not None else float('nan')):>{col_w}.4f}"
            print(row)

    print("=" * len(header))
    print()
    print("Caveats:")
    print("  - Our model conditions on intervention magnitude; ACTIVA does not.")
    print("  - ACTIVA treats time-series steps as i.i.d. (no temporal ordering).")
    print("  - MACE-TNP uses a fixed intervention value (not the true magnitude) at query time.")
    methods = [d.get("ate_method") for d in datasets]
    if len(set(m for m in methods if m)) > 1:
        zipped = ", ".join(f"{l}: {m}" for l, m in zip(labels, methods) if m)
        print(f"  - ATE method differs across runs ({zipped}); closed_form uses the prior-path mixture mean,")
        print(f"    sample_based estimates E[X] from `--ate-samples` draws of the inference distribution.")

    print()
    print("How to read these results:")
    print("  NLL          : Mean negative log-likelihood on interventional targets (lower = better).")
    print("  ATE MAE/RMSE : Error in predicted average treatment effect vs. ground truth (lower = better).")
    print("  outlier q=X h=[lo,hi)  : Fraction of x samples (whose horizon = query_time -")
    print("                 last_dm_time falls into bin [lo,hi)) that lie *outside* the X-HPD")
    print("                 region of p(X|time=query_time). A calibrated model gives 1-X.")
    print("                 Growing across bins → uncertainty doesn't scale fast enough.")
    print("  joint cov q=X : Fraction of all (n,t) observations inside the q-HPD region of the")
    print("                 joint predicted distribution (no time conditioning). Well-calibrated")
    print("                 → value ≈ q. Higher → underconfident; lower → overconfident.")
    print("  Joint Energy Score : Multivariate proper score on the full (vars + time) joint,")
    print("                 standardized per dim by std(dm) so the time axis doesn't dominate")
    print("                 the L2 distance (lower = better).")
    print("  Joint CRPS dim j : Per-dimension CRPS on the joint marginal (lower = better).")
    print("                 The 'time' entry is a sanity check on the time marginal.")
    print("  Cond Energy/Variogram h=[lo,hi)  : Two-sample score between model samples and")
    print("                 observations whose horizon falls in the bin, over the JOINT")
    print("                 (vars + horizon) vector — time is kept, not conditioned away (lower=better).")
    print("  Cond CRPS h=[lo,hi) var j : Per-variable CRPS (variable-only, time excluded —")
    print("                 a univariate score), same horizon-binned aggregation.")
    print("  bin samples h=...      : Total number of (n,k) x samples that fell into each bin")
    print("                 across all evaluated batches — useful for trusting the per-bin estimates.")
    print("  tcond <score> h=[lo,hi) : EXACT-time conditional scores. The model's joint over")
    print("                 (vars, time) is analytically conditioned on each observed time step t")
    print("                 (Schur complement / bucket routing); samples from p(X|t) are scored")
    print("                 against ALL ground-truth realizations recorded at that t, then")
    print("                 aggregated into horizon bins weighted by realization count. Unlike the")
    print("                 'cond' metrics above, these do not bin the model's own joint samples,")
    print("                 so a model cannot be flattered by time-mass misallocation — but note")
    print("                 they also do not PUNISH it; the joint scores do that.")
    print("  tcond points h=...     : Ground-truth points scored per bin. The Oracle's tcond is a")
    print("                 same-time LOO floor needing >=3 realizations per (row,t) group, so its")
    print("                 point counts cover a subset of the models'.")
    print("  split [full/desc/nondesc] : Same metric restricted to all M vars / descendants /")
    print("                 non-descendants of the intervened variable (intervened var excluded).")
    print("                 Computed on the time joint marginal: time stays as the last dim of the")
    print("                 marginal joint; no per-time-step conditioning.")


if __name__ == "__main__":
    main(tyro.cli(Args))
