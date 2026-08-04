#!/usr/bin/env python3
"""Render the two compact paper evaluation figures from eval comparison logs.

Replaces the previous four single-column figures
(``eval_summary_causal_split`` + ``cycl_...`` and ``eval_summary_horizon_skill``
+ ``cycl_...``) with two full-text-width figures that fold both datasets
(non-cyclical + cyclical) into one:

  1. ``causal_role_dumbbell.pdf`` -- two panels (non-cyclical | cyclical), each a
     dumbbell plot of the full/desc/non-desc score split per method, expressed as
     *excess over the Oracle floor* (Oracle = 0 reference line). Replaces both
     causal-split bar charts.
  2. ``horizon_skill_grid.pdf`` -- a 2x3 grid (rows = dataset, cols = metric) of
     excess-over-Oracle vs. forecast horizon, one CI-banded line per method.
     Replaces both horizon figures. Uses the exact-time conditional (tcond)
     rows when present (auto-detected), falling back to binned ``cond``.

Parsing is shared with ``plot_eval_summary.py``; this script only changes the
visual encoding, naming (GMM -> GMR), method order, and palette.

Usage (run from repo root):
  python3 evaluations/plot_paper_figs.py \
      evaluations/eval_base_gmmdec_best.out:non-cyclical \
      evaluations/eval_base_gmmdec_cycl_best.out:cyclical \
      --outdir evaluations
"""
import argparse
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_eval_summary import (
    parse_comparison,
    detect_cond_prefix,
    cond_series,
    split_values,
    joint_crps_per_method,
)

# ----------------------------------------------------------------------------
# Shared identity: fixed order, one palette keyed to method, GMM -> GMR.
# ----------------------------------------------------------------------------
# (data key, display name, color) in the canonical draw/legend order.
METHODS = [
    ("Our SimpleCVAE", "Ours",     "#378ADD"),  # blue
    ("MACE-TNP",       "MACE-TNP", "#639922"),  # green
    ("ACTIVA",         "ACTIVA",   "#E24B4A"),  # red
    ("GMM-cond",       "GMR",      "#7F77DD"),  # purple
]
ORDER = [k for k, _, _ in METHODS]
DISPLAY = {k: d for k, d, _ in METHODS}
COLOR = {k: c for k, _, c in METHODS}
ORACLE_KEY = "Oracle"
ORACLE_GRAY = "#777777"

# metric block name -> split score key (Energy/Variogram standardized scores).
DUMBBELL_BLOCKS = [("Energy", "Energy"), ("Variogram", "Variogram")]
HORIZON_COLS = [
    ("Energy Score", "Conditional Energy Score"),
    ("Variogram", "Conditional Variogram"),
    ("CRPS", "Conditional CRPS"),
]


# ----------------------------------------------------------------------------
# Figure A -- causal-role dumbbell
# ----------------------------------------------------------------------------

def _excess_split(table, score):
    """Return ({method: {part: excess}}, {method: full_ci}) for the role split.

    ``score`` is the split key (e.g. "Energy"); excess = method - Oracle for the
    matching part/metric."""
    sv = split_values(table, score)  # {part: {method: (val, ci)}}
    out, ci_full = {}, {}
    for k in ORDER:
        out[k] = {}
        for part in ("full", "desc", "nondesc"):
            if part in sv and k in sv[part] and ORACLE_KEY in sv[part]:
                out[k][part] = sv[part][k][0] - sv[part][ORACLE_KEY][0]
        if "full" in sv and k in sv["full"]:
            ci_full[k] = sv["full"][k][1]
    return out, ci_full


def _excess_crps_single(table):
    """Single per-variable joint CRPS (time excluded) as excess over Oracle.

    The split CRPS rows exist but include the dominating time marginal on an
    un-standardized scale (~4-10), incompatible with the shared x-range used
    across the standardized Energy/Variogram blocks. So CRPS is shown as a
    single diamond using the standardized-scale joint CRPS instead."""
    cv = joint_crps_per_method(table)
    base = cv[ORACLE_KEY][0]
    return {k: (cv[k][0] - base, cv[k][1]) for k in ORDER if k in cv}


def fig_causal_dumbbell(datasets, out):
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(7.0, 4.4), squeeze=False,
                             sharex=False, sharey=True)
    axes = axes[0]

    blocks = [b[0] for b in DUMBBELL_BLOCKS] + ["CRPS"]
    n_blocks = len(blocks)
    n_meth = len(ORDER)
    row_h = 1.0
    block_gap = 1.0
    block_span = n_meth * row_h

    # y position (top -> bottom): block 0 (Energy) at top.
    def y_of(bi, mi):
        top = (n_blocks - bi) * block_span + (n_blocks - 1 - bi) * block_gap
        return top - (mi + 0.5) * row_h

    for pi, (dsname, _methods, table) in enumerate(datasets):
        ax = axes[pi]
        block_data = {bname: _excess_split(table, skey)
                      for bname, skey in DUMBBELL_BLOCKS}
        crps = _excess_crps_single(table)

        ax.axvline(0.0, color=ORACLE_GRAY, ls="--", lw=1.2, zorder=1)

        for bi, bname in enumerate(blocks):
            for mi, k in enumerate(ORDER):
                y = y_of(bi, mi)
                c = COLOR[k]
                if bname == "CRPS":
                    if k not in crps:
                        continue
                    val, _ci = crps[k]
                    ax.plot(val, y, marker="D", color=c, ms=7, zorder=4)
                    continue
                parts = block_data[bname][0][k]
                nd = parts.get("nondesc")
                de = parts.get("desc")
                jo = parts.get("full")
                xs = [v for v in (nd, de, jo) if v is not None]
                if xs:
                    ax.plot([min(xs), max(xs)], [y, y], color=c, lw=2, zorder=2)
                if nd is not None:
                    ax.plot(nd, y, marker="o", mfc="white", mec=c, mew=2,
                            ms=7, zorder=4)
                if de is not None:
                    ax.plot(de, y, marker="o", color=c, ms=7, zorder=4)
                if jo is not None:
                    ax.plot(jo, y, marker="D", color=c, ms=7, zorder=4)

        # block separators + left labels
        yticks, yticklabels = [], []
        for bi, bname in enumerate(blocks):
            yticks.append(y_of(bi, (n_meth - 1) / 2.0))
            yticklabels.append(bname)
            if bi < n_blocks - 1:
                ysep = y_of(bi, n_meth - 1) - row_h / 2.0 - block_gap / 2.0
                ax.axhline(ysep, color="0.85", lw=0.8, zorder=0)
        ax.set_ylim(y_of(n_blocks - 1, n_meth - 1) - row_h, y_of(0, 0) + row_h)
        if pi == 0:
            ax.set_yticks(yticks)
            ax.set_yticklabels(yticklabels, fontweight="bold")
        ax.set_title(dsname)
        ax.grid(axis="x", alpha=0.25)
        ax.annotate("Oracle floor", xy=(0, ax.get_ylim()[1]),
                    xytext=(3, -3), textcoords="offset points",
                    fontsize=7, color=ORACLE_GRAY, ha="left", va="top")

    # shared legend: method colors + role marker shapes.
    meth_handles = [Line2D([0], [0], color=COLOR[k], lw=2, marker="s", ms=6,
                           label=DISPLAY[k]) for k in ORDER]
    role_handles = [
        Line2D([0], [0], marker="o", mfc="white", mec="0.3", mew=2, ls="none",
               ms=7, label="non-descendant"),
        Line2D([0], [0], marker="o", color="0.3", ls="none", ms=7,
               label="descendant"),
        Line2D([0], [0], marker="D", color="0.3", ls="none", ms=7,
               label="all vars / joint"),
    ]
    # combined single legend (methods + role markers) tucked above the panels.
    handles = meth_handles + [Line2D([0], [0], color="none", label="")] + \
        role_handles
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.4, columnspacing=1.0, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.text(0.5, 0.02, "excess over Oracle floor (lower = better)",
             ha="center", fontsize=9)
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Figure B -- horizon-skill 2x3 grid
# ----------------------------------------------------------------------------

def fig_horizon_grid(datasets, out):
    nrow = len(datasets)
    ncol = len(HORIZON_COLS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, 4.6), squeeze=False,
                             sharex=True)
    # share y within each column so the two datasets are comparable per metric.
    for c in range(ncol):
        base = axes[0][c]
        for r in range(1, nrow):
            axes[r][c].sharey(base)

    for r, (dsname, _methods, table) in enumerate(datasets):
        prefix = detect_cond_prefix(table)
        for c, (score, coltitle) in enumerate(HORIZON_COLS):
            ax = axes[r][c]
            centers, per_bin = cond_series(table, score, prefix=prefix)
            x = np.asarray(centers)
            oracle = np.array([b[ORACLE_KEY][0] for b in per_bin])
            ax.axhline(0.0, color=ORACLE_GRAY, ls="--", lw=1.2, zorder=2)
            for k in ORDER:
                if k not in per_bin[0]:
                    continue
                y = np.array([b[k][0] for b in per_bin]) - oracle
                ci = np.array([b[k][1] for b in per_bin])
                if np.all(np.isnan(y)):
                    continue
                ax.plot(x, y, color=COLOR[k], lw=1.8, marker="o", ms=3,
                        zorder=4, label=DISPLAY[k])
                if not np.all(np.isnan(ci)):
                    ax.fill_between(x, y - ci, y + ci, color=COLOR[k],
                                    alpha=0.16, zorder=2)
            if r == 0:
                ax.set_title(coltitle, fontsize=9)
            if r == nrow - 1:
                ax.set_xlabel("forecast horizon")
            if c == 0:
                ax.set_ylabel(dsname, fontsize=10, fontweight="bold")
            ax.grid(alpha=0.25)
        axes[r][0].annotate("Oracle floor", xy=(0.02, 0.0),
                            xycoords=("axes fraction", "data"),
                            xytext=(0, 3), textcoords="offset points",
                            fontsize=7, color=ORACLE_GRAY, va="bottom")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0.05, 0, 1, 0.97))
    fig.supylabel("excess over Oracle (lower = better)", fontsize=9, x=0.035)
    fig.savefig(out, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="path[:DatasetName] per .out file")
    ap.add_argument("--outdir", default="evaluations")
    args = ap.parse_args()

    datasets = []
    for spec in args.inputs:
        if ":" in spec:
            path, name = spec.rsplit(":", 1)
        else:
            path, name = spec, os.path.basename(spec).replace(".out", "")
        methods, table = parse_comparison(path)
        datasets.append((name, methods, table))
        print(f"parsed {path}: {len(table)} rows, prefix="
              f"{detect_cond_prefix(table)}")

    fig_causal_dumbbell(datasets, os.path.join(args.outdir,
                                               "causal_role_dumbbell.pdf"))
    fig_horizon_grid(datasets, os.path.join(args.outdir,
                                            "horizon_skill_grid.pdf"))


if __name__ == "__main__":
    main()
