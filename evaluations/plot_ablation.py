#!/usr/bin/env python3
"""Render the ablation figure from evaluation .out logs.

The ablation crosses the model's two temporal design choices, the expressive
per-variable latent (L=8 + flow prior) and the bucketed-time decoder:

  Full              = expressive latent    + bucket decoder
  - expressiveness  = base (L=1) latent    + bucket decoder
  - bucket decoder  = expressive latent    + plain GMM decoder
  base              = base (L=1) latent    + plain GMM decoder

This script plots the horizon-resolved view; the paper reports the same four
variants as a table (joint and near-horizon scores) built with
print_comparison.py. Pass whichever subset of the four you want to plot.

Each variant was evaluated with the *same* comparison harness as the main
results, so the ablated model lives in the "Our SimpleCVAE" column of its own
.out file (the baseline columns are identical across files and are ignored
here, except Oracle, which we draw as the irreducible floor).

The figure is a trellis (rows = datasets, cols = score) of the horizon-resolved
conditional Energy / Variogram score, one CI-banded line per ablation variant,
with the Oracle floor shaded underneath -- this exposes *where* along the
forecast horizon each component helps, which the single joint number hides.

Inputs are `path:Config:Dataset` triples; files sharing a Dataset become one
trellis row.

Example (run from the evaluations/ directory):
  python3 plot_ablation.py \
      eval_blooming_bird_best.out:Full:Non-cyclical \
      eval_base_bucket_best.out:'-expressiveness':Non-cyclical \
      eval_expr_gmmdec_best.out:'-bucket decoder':Non-cyclical \
      eval_copper_flower_best.out:Full:Cyclical \
      eval_base_bucket_cycl_best.out:'-expressiveness':Cyclical \
      eval_expr_gmmdec_cycl_best.out:'-bucket decoder':Cyclical \
      --prefix ablation
"""
import argparse
from collections import OrderedDict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_eval_summary import parse_comparison, horizon_series

OURS_COL = "Our SimpleCVAE"
ORACLE_COL = "Oracle"

# config -> (display, color, linestyle, emphasize)
CONFIG_STYLE = OrderedDict([
    ("Full",             ("Full model",            "#1f77b4", "-",  True)),
    ("-expressiveness",  (r"$-$ expressiveness",   "#ff7f0e", "--", False)),
    ("-bucket decoder",  (r"$-$ bucket decoder",   "#2ca02c", "-.", False)),
])


def cfg_style(cfg):
    if cfg in CONFIG_STYLE:
        return CONFIG_STYLE[cfg]
    return (cfg, None, "-", False)


def fig_ablation_horizon(datasets, out, scores=("Energy Score", "Variogram")):
    """datasets: list of (dsname, [(cfg, table), ...])."""
    nrow, ncol = len(datasets), len(scores)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(5.0 * ncol, 3.3 * nrow), squeeze=False, sharex=True
    )
    for r, (dsname, variants) in enumerate(datasets):
        for c, score in enumerate(scores):
            ax = axes[r][c]
            # Oracle floor (shared across variants -- take it from the first one)
            _, first_tbl = variants[0]
            centers, per_bin = horizon_series(first_tbl, score)
            x = np.asarray(centers)
            yo = np.array([b[ORACLE_COL][0] for b in per_bin])
            ax.plot(x, yo, color="#555555", ls=":", lw=1.3, zorder=2)
            ax.fill_between(x, np.zeros_like(yo), yo, color="#555555",
                            alpha=0.08, zorder=1, label="Oracle (floor)")
            # one line per ablation config
            for cfg, table in variants:
                disp, color, ls, emph = cfg_style(cfg)
                centers, per_bin = horizon_series(table, score)
                x = np.asarray(centers)
                y = np.array([b[OURS_COL][0] for b in per_bin])
                ci = np.array([b[OURS_COL][1] for b in per_bin])
                lw = 2.6 if emph else 1.7
                ax.plot(x, y, color=color, ls=ls, lw=lw, marker="o", ms=4,
                        zorder=4 if emph else 3, label=disp)
                if not np.all(np.isnan(ci)):
                    ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.13,
                                    zorder=2)
            if r == 0:
                ax.set_title(f"Conditional {score}")
            if r == nrow - 1:
                ax.set_xlabel("forecast horizon")
            if c == 0:
                ax.set_ylabel(f"{dsname}\nscore (lower = better)")
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


def fig_ablation_joint(datasets, out, scores=("Joint Energy Score (std.)",
                                              "Variogram Score (std.)")):
    """Compact companion: grouped bars of the joint scores per variant."""
    nrow, ncol = len(datasets), len(scores)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow),
                             squeeze=False)
    for r, (dsname, variants) in enumerate(datasets):
        for c, score in enumerate(scores):
            ax = axes[r][c]
            cfgs = [cfg for cfg, _ in variants]
            xpos = np.arange(len(cfgs))
            vals = np.array([tbl[score][OURS_COL][0] for _, tbl in variants])
            cis = np.array([tbl[score][OURS_COL][1] for _, tbl in variants])
            colors = [cfg_style(cfg)[1] for cfg in cfgs]
            ax.bar(xpos, vals, 0.6, yerr=cis, capsize=3, color=colors,
                   edgecolor="k", lw=0.4)
            # oracle floor line
            yo = variants[0][1][score][ORACLE_COL][0]
            ax.axhline(yo, color="#555555", ls=":", lw=1.3)
            ax.text(len(cfgs) - 0.5, yo, " Oracle", va="bottom", ha="right",
                    fontsize=7, color="#555555")
            ax.set_xticks(xpos)
            ax.set_xticklabels([cfg_style(cfg)[0] for cfg in cfgs],
                               rotation=20, ha="right", fontsize=8)
            short = score.replace(" (std.)", "").replace(" Score", "")
            ax.set_title(f"{short}" if nrow == 1 else f"{dsname}: {short}")
            if c == 0:
                ax.set_ylabel((f"{dsname}\n" if nrow > 1 else "") +
                              "score (lower = better)")
            ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+",
                    help="path:Config:Dataset for each ablation .out file")
    ap.add_argument("--prefix", default="ablation")
    args = ap.parse_args()

    grouped = OrderedDict()
    for spec in args.inputs:
        path, cfg, dsname = spec.rsplit(":", 2)
        _, table = parse_comparison(path)
        grouped.setdefault(dsname, []).append((cfg, table))
        print(f"parsed {path}: config={cfg!r}, dataset={dsname!r}")

    datasets = list(grouped.items())
    fig_ablation_horizon(datasets, f"{args.prefix}_horizon.pdf")
    fig_ablation_joint(datasets, f"{args.prefix}_joint.pdf")


if __name__ == "__main__":
    main()
