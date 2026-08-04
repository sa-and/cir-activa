"""
Convert our joblib training data to ACTIVA's npz format.

Our format (joblib):  list of (dm, x, graph, iv) tuples
  dm:    (n_obs, n_vars+1)          observational time series, last col is time
  x:     (n_int*n_traj, n_vars+1)  interventional trajectories
  graph: (n_vars+1, n_vars+1)      adjacency matrix (time node included)
  iv:    (n_vars+1,)                intervention vector (nonzero index = which variable)

ACTIVA format (npz):
  input:       (n_scms, n_obs, n_vars)
  target_data: (n_interventions, n_scms, n_targets, n_int_samples, n_vars)
  graphs:      (n_scms, n_vars, n_vars)
  targets:     (n_scms, n_interventions, n_targets, n_vars)

Mapping decisions:
  - Time column is KEPT as a regular variable (not stripped), so n_vars = 4.
  - n_interventions = 1 (single intervention type: Normal(0.2, 0.05) additive).
  - n_targets = 1 (each sample has one intervention target).
  - targets[scm, 0, 0, :] = intervention vector (actual value at the intervened variable).

Usage (pre-split files):
  python convert_data_for_activa.py \\
    --train-path ./data/generated/full025chuncks_mean_5000_5perscm_5inttraj_train.joblib \\
    --val-path   ./data/generated/full025chuncks_mean_5000_5perscm_5inttraj_val.joblib \\
    --test-path  ./data/generated/full025chuncks_mean_5000_5perscm_5inttraj_test.joblib \\
    --output-base ./data/cir_5perscm_5inttraj

Usage (single file, auto-split):
  python convert_data_for_activa.py \\
    --input-path ./full025chuncks_mean_1000_3perscm.joblib \\
    --output-base ./data/cir_activa
"""

import joblib
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import tyro


@dataclass
class Args:
    output_base: str
    # Pre-split mode
    train_path: Optional[str] = None
    val_path:   Optional[str] = None
    test_path:  Optional[str] = None
    # Single-file mode
    input_path:  Optional[str] = None
    train_frac:  float = 0.8
    val_frac:    float = 0.1


def load_joblib(path: str):
    print(f"  Loading {path} ...", flush=True)
    raw = joblib.load(path)
    dm, x, graph, iv = zip(*raw)
    return (
        np.array(dm,    dtype=np.float32),
        np.array(x,     dtype=np.float32),
        np.array(graph, dtype=np.float32),
        np.array(iv,    dtype=np.float32),
    )


def save_split(dm, x, graph, iv, path):
    N, n_obs, n_vars = dm.shape
    n_int_samples = x.shape[1]
    target_data = x[:, np.newaxis, :, :]          # (N, 1, n_int_samples, n_vars)
    target_data = target_data[np.newaxis]          # (1, N, 1, n_int_samples, n_vars)
    targets = iv[:, np.newaxis, np.newaxis, :]     # (N, 1, 1, n_vars)
    np.savez(path, input=dm, target_data=target_data, graphs=graph, targets=targets)
    print(f"  Saved {path}  (N={N}, n_obs={n_obs}, n_vars={n_vars}, n_int_samples={n_int_samples})")


def convert(args: Args) -> None:
    if args.train_path is not None:
        # Pre-split mode
        splits = {}
        for name, path in [("train", args.train_path), ("val", args.val_path), ("test", args.test_path)]:
            if path is not None:
                splits[name] = load_joblib(path)
    elif args.input_path is not None:
        # Single-file mode: load and split
        dm, x, graph, iv = load_joblib(args.input_path)
        N = dm.shape[0]
        n_train = int(N * args.train_frac)
        n_val   = int(N * args.val_frac)
        splits = {
            "train": (dm[:n_train],          x[:n_train],          graph[:n_train],          iv[:n_train]),
            "val":   (dm[n_train:n_train+n_val], x[n_train:n_train+n_val], graph[n_train:n_train+n_val], iv[n_train:n_train+n_val]),
            "test":  (dm[n_train+n_val:],    x[n_train+n_val:],    graph[n_train+n_val:],    iv[n_train+n_val:]),
        }
    else:
        raise ValueError("Provide either --train-path/--val-path/--test-path or --input-path")

    for split_name, (dm, x, graph, iv) in splits.items():
        save_split(dm, x, graph, iv, f"{args.output_base}_{split_name}.npz")

    # Print example shapes
    ex_name = next(iter(splits))
    ex = np.load(f"{args.output_base}_{ex_name}.npz")
    print("\nSaved shapes (from first split):")
    for k in ex.files:
        print(f"  {k}: {ex[k].shape}")


if __name__ == "__main__":
    convert(tyro.cli(Args))
