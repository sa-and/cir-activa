#!/usr/bin/env python3
"""Parse evaluation .out logs and render compact paper figures.

Reads one or more `eval_*.out` files (NOT the results_*.json, which only hold
the latest single eval). Each .out file is treated as one *dataset* (e.g.
standard vs. cyclical) and contributes one row to the trellis figure.

Two figures are produced:
  1. <prefix>_horizon_skill.png  -- trellis of conditional Energy / Variogram
     scores vs. forecast horizon, one CI-banded line per method, Oracle drawn
     as an "irreducible floor".
  2. <prefix>_causal_split.png   -- grouped bars of the full/desc/non-desc
     Energy-score split per method (does causal structure matter).

Usage:
  python3 plot_eval_summary.py eval_blooming_bird_best.out
  python3 plot_eval_summary.py standard.out:Standard cyclical.out:Cyclical \
      --prefix paper_main

Example (run from repo root, single dataset):
  python3 evaluations/plot_eval_summary.py \
      eval_copper_flower_best.out:Standard --prefix copper

Example (trellis, standard vs. cyclical -> 2 rows):
  python3 evaluations/plot_eval_summary.py \
      eval_copper_flower_best.out:Standard \
      eval_cyclical_best.out:Cyclical \
      --prefix paper_main
"""
import re
import sys
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------

SPLIT_RE = re.compile(r"\s{2,}")  # columns are separated by >=2 spaces


def _to_float(tok):
    tok = tok.strip().lstrip("±").lstrip("+")  # strip leading "±"
    try:
        return float(tok)
    except ValueError:
        return np.nan


def parse_comparison(path):
    """Return (methods, table) where table[label] = {method: (val, ci)}."""
    with open(path) as f:
        lines = f.read().splitlines()

    # locate the comparison block
    try:
        start = next(i for i, l in enumerate(lines) if "COMPARISON RESULTS" in l)
    except StopIteration:
        raise SystemExit(f"No 'COMPARISON RESULTS' block found in {path}")

    # header line = first line after start that contains 'Metric'
    hdr_idx = next(i for i in range(start, len(lines)) if lines[i].lstrip().startswith("Metric"))
    methods = SPLIT_RE.split(lines[hdr_idx].strip())[1:]  # drop 'Metric'

    table = {}
    last_label = None
    for l in lines[hdr_idx + 1:]:
        s = l.strip()
        if not s or set(s) <= set("-=") :
            continue
        if s.startswith("Caveats") or s.startswith("How to read"):
            break
        parts = SPLIT_RE.split(s)
        label, vals = parts[0], parts[1:]
        if label.startswith("±"):  # this is a CI line for the previous label
            if last_label is not None and len(vals) == len(methods):
                for m, v in zip(methods, vals):
                    val = table[last_label][m][0]
                    table[last_label][m] = (val, _to_float(v))
            continue
        if len(vals) != len(methods):
            continue  # skip non-tabular / partial lines
        table[label] = {m: (_to_float(v), np.nan) for m, v in zip(methods, vals)}
        last_label = label
    return methods, table


def detect_cond_prefix(table):
    """Prefer the exact-time conditional ("tcond") rows when present; fall back
    to the legacy binned-joint-sample "cond" rows otherwise."""
    return "tcond" if any(l.startswith("tcond ") for l in table) else "cond"


def horizon_series(table, score_name, prefix="cond"):
    """Collect <prefix> <score> per bin -> dict[label]; returns (centers, per_method)."""
    pat = re.compile(rf"{prefix} {re.escape(score_name)} h=\[([\d.]+),([\d.]+)\)")
    rows = []
    for label in table:
        m = pat.fullmatch(label)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            rows.append((lo, hi, label))
    rows.sort()
    centers = [0.5 * (lo + hi) for lo, hi, _ in rows]
    return centers, [table[lbl] for _, _, lbl in rows]


def crps_horizon_series(table, prefix="cond"):
    """Per-horizon CRPS, averaged over the per-variable entries.

    CRPS is logged per variable (``cond CRPS h=[lo,hi) var j``) and -- unlike
    the Energy/Variogram conditional scores -- is *not* standardized per dim.
    For each bin we average over variables; the CI is combined in quadrature
    (sqrt(sum ci^2)/n) as a display approximation.
    """
    pat = re.compile(rf"{prefix} CRPS h=\[([\d.]+),([\d.]+)\) var (\d+)")
    bins = {}
    for label in table:
        m = pat.fullmatch(label)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            bins.setdefault((lo, hi), []).append(label)
    rows = sorted(bins.items())
    centers = [0.5 * (lo + hi) for (lo, hi), _ in rows]
    per_bin = []
    for _, labels in rows:
        methods = list(table[labels[0]].keys())
        agg = {}
        for meth in methods:
            vals = np.array([table[l][meth][0] for l in labels])
            cis = np.array([table[l][meth][1] for l in labels])
            ci = float(np.sqrt(np.nansum(cis ** 2)) / len(cis))
            agg[meth] = (float(np.mean(vals)), ci)
        per_bin.append(agg)
    return centers, per_bin


def cond_series(table, score_name, prefix="cond"):
    """Dispatch: CRPS needs per-variable averaging; others are per-bin."""
    if score_name == "CRPS":
        return crps_horizon_series(table, prefix=prefix)
    return horizon_series(table, score_name, prefix=prefix)


def joint_crps_per_method(table):
    """Per-method whole-horizon CRPS, averaged over the variables (time excluded).

    The logged ``joint CRPS dim j`` values are per-dimension; the last dim is the
    time marginal (label contains ``(time)``) whose CRPS is on a different,
    much larger scale, so we drop it and average the variable dims. The CI is
    combined in quadrature (sqrt(sum ci^2)/n) as a display approximation.
    """
    pat = re.compile(r"joint CRPS dim \d+$")  # variable dims only; time dim ends in "(time)"
    labels = [l for l in table if pat.fullmatch(l)]
    methods = list(table[labels[0]].keys()) if labels else []
    out = {}
    for m in methods:
        vals = np.array([table[l][m][0] for l in labels])
        cis = np.array([table[l][m][1] for l in labels])
        ci = float(np.sqrt(np.nansum(cis ** 2)) / len(cis)) if len(cis) else np.nan
        out[m] = (float(np.mean(vals)), ci)
    return out


def split_values(table, score_name):
    """Return dict[part] = {method: (val, ci)} for full/desc/nondesc."""
    out = {}
    for part in ("full", "desc", "nondesc"):
        lbl = f"split {score_name} [{part}]"
        if lbl in table:
            out[part] = table[lbl]
    return out


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------

# method -> (display, color, is_oracle, emphasize)
STYLE = {
    "Our SimpleCVAE": ("Ours", "#1f77b4", False, True),
    "MACE-TNP":       ("MACE-TNP", "#2ca02c", False, False),
    "ACTIVA":         ("ACTIVA", "#d62728", False, False),
    "GMM-cond":       ("GMM", "#9467bd", False, False),
    "Oracle":         ("Oracle", "#555555", True, False),
}


def style_for(method):
    if method in STYLE:
        return STYLE[method]
    return (method, None, "oracle" in method.lower(), False)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def fig_horizon_skill(datasets, out,
                      scores=("Energy Score", "Variogram", "CRPS")):
    nrow, ncol = len(datasets), len(scores)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(5.0 * ncol, 3.4 * nrow), squeeze=False, sharex=True
    )
    for r, (dsname, methods, table) in enumerate(datasets):
        prefix = detect_cond_prefix(table)
        for c, score in enumerate(scores):
            ax = axes[r][c]
            centers, per_bin = cond_series(table, score, prefix=prefix)
            x = np.asarray(centers)
            # The Oracle is the irreducible floor; re-express every score as the
            # *excess* above it (Oracle -> 0). This puts the floor on the x-axis
            # and stops the near-floor methods from being visually squashed by
            # the much larger absolute scores (e.g. ACTIVA), so the
            # method-vs-method gaps -- largest at short horizons -- become legible.
            oracle = np.zeros(len(per_bin))
            for method in methods:
                if style_for(method)[2]:
                    oracle = np.array([b[method][0] for b in per_bin])
                    break
            ax.axhline(0.0, color="#555555", ls="--", lw=1.3, zorder=2,
                       label="Oracle (floor)")
            # plot the competing methods as excess over the Oracle floor
            for method in methods:
                disp, color, is_oracle, emph = style_for(method)
                if is_oracle:
                    continue
                y = np.array([b[method][0] for b in per_bin]) - oracle
                ci = np.array([b[method][1] for b in per_bin])
                if np.all(np.isnan(y)):
                    continue
                lw = 2.6 if emph else 1.6
                ax.plot(x, y, color=color, lw=lw, marker="o", ms=4,
                        zorder=4 if emph else 3, label=disp)
                if not np.all(np.isnan(ci)):
                    ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.18,
                                    zorder=2)
            if r == 0:
                ttl = (f"Conditional {score} (exact-t)" if prefix == "tcond"
                       else f"Conditional {score}")
                ax.set_title(ttl)
            if r == nrow - 1:
                ax.set_xlabel("forecast horizon")
            if c == 0:
                ax.set_ylabel(f"{dsname}\nexcess over Oracle (lower = better)")
            ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
            ax.grid(alpha=0.25)
    # single legend (from the last axis)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


def fig_causal_split(datasets, out, scores=("Energy", "Variogram", "CRPS"),
                     include_oracle=True):
    from matplotlib.patches import Patch

    nrow, ncol = len(datasets), len(scores)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.8 * ncol, 3.6 * nrow),
                             squeeze=False)
    parts = ("full", "desc", "nondesc")
    hatches = {"full": "", "desc": "//", "nondesc": ".."}
    part_label = {"full": "all vars", "desc": "descendants", "nondesc": "non-desc."}
    w = 0.26
    for r, (dsname, methods, table) in enumerate(datasets):
        for c, score in enumerate(scores):
            ax = axes[r][c]
            comp = [m for m in methods if include_oracle or not style_for(m)[2]]
            xpos = np.arange(len(comp))
            colors = [style_for(m)[1] for m in comp]
            if score == "CRPS":
                # CRPS is a univariate marginal score; the per-role split is only
                # available with the (dominating) time dim, so on the joint we
                # show one bar per method = CRPS averaged over the variables with
                # time excluded -- comparable to the horizon-resolved CRPS panel.
                cv = joint_crps_per_method(table)
                vals = np.array([cv[m][0] for m in comp])
                cis = np.array([cv[m][1] for m in comp])
                ax.bar(xpos, vals, 0.6, yerr=cis, capsize=2, color=colors,
                       edgecolor="k", lw=0.4)
                ax.set_xticks(xpos)
                ax.set_xticklabels([style_for(m)[0] for m in comp], rotation=0,
                                   fontsize=8)
                ttl = score if nrow == 1 else f"{dsname}: {score}"
                ax.set_title(f"{ttl} (time excl.)")
                if c == 0:
                    ax.set_ylabel((f"{dsname}\n" if nrow > 1 else "") +
                                  "score (lower = better)")
                ax.grid(axis="y", alpha=0.25)
                continue
            sv = split_values(table, score)
            for i, part in enumerate(parts):
                if part not in sv:
                    continue
                vals = np.array([sv[part][m][0] for m in comp])
                cis = np.array([sv[part][m][1] for m in comp])
                ax.bar(xpos + (i - 1) * w, vals, w, yerr=cis, capsize=2,
                       color=colors, edgecolor="k", lw=0.4, hatch=hatches[part],
                       alpha=0.95 if part == "full" else 0.7)
            ax.set_xticks(xpos)
            ax.set_xticklabels([style_for(m)[0] for m in comp], rotation=0,
                               fontsize=8)
            ttl = score if nrow == 1 else f"{dsname}: {score}"
            ax.set_title(f"{ttl} by causal role")
            if c == 0:
                ax.set_ylabel((f"{dsname}\n" if nrow > 1 else "") +
                              "score (lower = better)")
            ax.grid(axis="y", alpha=0.25)
    # one shared hatch legend (neutral gray, so it reads as part-not-method)
    legend_handles = [Patch(facecolor="0.8", edgecolor="k", hatch=hatches[p],
                            label=part_label[p]) for p in parts]
    axes[0][0].legend(handles=legend_handles, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+",
                    help="path[:DatasetName] for each .out file")
    ap.add_argument("--prefix", default="eval_summary")
    args = ap.parse_args()

    datasets = []
    for spec in args.inputs:
        if ":" in spec and not spec[1:3] == ":\\":
            path, name = spec.rsplit(":", 1)
        else:
            path, name = spec, None
        methods, table = parse_comparison(path)
        if name is None:
            name = path.split("/")[-1].replace(".out", "")
        datasets.append((name, methods, table))
        print(f"parsed {path}: methods={methods}, {len(table)} rows")

    fig_horizon_skill(datasets, f"{args.prefix}_horizon_skill.pdf")
    fig_causal_split(datasets, f"{args.prefix}_causal_split.pdf")


if __name__ == "__main__":
    main()
