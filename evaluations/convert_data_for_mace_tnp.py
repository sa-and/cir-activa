"""
Convert our joblib training data directly to MACE-TNP's HDF5 format.

Our format (joblib):  list of (dm, x, graph, iv) tuples
  dm:    (n_obs, n_vars+1)          observational time series, last col is time
  x:     (n_int*n_traj, n_vars+1)  interventional trajectories
  graph: (n_vars+1, n_vars+1)      adjacency matrix (time node included)
  iv:    (n_vars+1,)                intervention vector (nonzero = which variable)

MACE-TNP HDF5 per example:
  obs_data        : (n_obs, D)    float32
  int_data        : (n_int, D)    float32
  causal_graphs   : (D, D)        float32
  intvn_indices   : scalar int64
  intvn_values    : scalar float32   ← intervention magnitude (iv[intvn_idx])
  variable_counts : scalar int64

Mapping decisions:
  - Time column is KEPT (D = n_vars+1 = 4 for 3-variable CIR data).
  - intvn_index = argmax(abs(iv[:-1])) — excludes time column (never intervened).
  - intvn_values = iv[intvn_idx] — the actual intervention level, stored so that
    train_mace_tnp_cir.py can build the dummy query token the same way predict() does,
    eliminating the training-inference mismatch in the Amortized repo's training loop.
  - Each row in the joblib list becomes one HDF5 example.

Usage (pre-split files):
  python convert_data_for_mace_tnp.py \\
    --train-path ./full025chuncks_mean_1000_3perscm_train.joblib \\
    --val-path   ./full025chuncks_mean_1000_3perscm_val.joblib \\
    --test-path  ./full025chuncks_mean_1000_3perscm_test.joblib \\
    --output-dir /var/scratch/asr448/data/mace_tnp/cir_3perscm

Usage (single file, auto-split):
  python convert_data_for_mace_tnp.py \\
    --input-path ./full025chuncks_mean_1000_3perscm.joblib \\
    --output-dir /var/scratch/asr448/data/mace_tnp/cir_3perscm
"""

import argparse
import os
from typing import Optional

import h5py
import joblib
import numpy as np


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


def build_examples(dm: np.ndarray, x: np.ndarray,
                   graph: np.ndarray, iv: np.ndarray) -> list:
    """One HDF5 example per row in the joblib list."""
    N = dm.shape[0]
    examples = []
    for i in range(N):
        # argmax over variable columns only (exclude time column at index -1)
        intvn_idx = int(np.argmax(np.abs(iv[i, :-1])))
        examples.append({
            'obs_data':        dm[i],                       # (n_obs, D)
            'int_data':        x[i],                        # (n_int, D)
            'causal_graphs':   graph[i],                    # (D, D)
            'intvn_indices':   np.int64(intvn_idx),
            'intvn_values':    np.float32(iv[i, intvn_idx]),
            'variable_counts': np.int64(dm.shape[-1]),
        })
    return examples


def write_hdf5_chunk(examples: list, out_path: str) -> None:
    """Write a list of example dicts into a single HDF5 file."""
    N = len(examples)
    first = examples[0]
    shapes = {k: np.array(v).shape for k, v in first.items()}
    dtypes = {
        'obs_data':        np.float32,
        'int_data':        np.float32,
        'causal_graphs':   np.float32,
        'intvn_indices':   np.int64,
        'intvn_values':    np.float32,
        'variable_counts': np.int64,
    }

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else '.', exist_ok=True)

    with h5py.File(out_path, 'w') as f:
        dsets = {}
        for key, shape in shapes.items():
            full_shape = (N,) + shape if shape else (N,)
            dsets[key] = f.create_dataset(key, shape=full_shape, dtype=dtypes[key])

        for idx, ex in enumerate(examples):
            for key in shapes:
                val = np.array(ex[key])
                if val.shape:
                    dsets[key][idx] = val
                else:
                    dsets[key][idx] = val.item()


def convert_split(examples: list, split_dir: str, examples_per_file: int = 128) -> None:
    """Chunk examples into numbered HDF5 files and write to split_dir.

    Truncates to a multiple of examples_per_file so all chunks have equal size,
    required by MultipleFileDataset which assumes uniform chunk size.
    """
    os.makedirs(split_dir, exist_ok=True)
    n_usable = (len(examples) // examples_per_file) * examples_per_file
    if n_usable < len(examples):
        print(f"  Truncating {len(examples)} → {n_usable} examples "
              f"(divisible by {examples_per_file})")
    examples = examples[:n_usable]
    chunk_idx = 0
    for start in range(0, n_usable, examples_per_file):
        chunk = examples[start:start + examples_per_file]
        out_path = os.path.join(split_dir, f'chunk_{chunk_idx:04d}.hdf5')
        write_hdf5_chunk(chunk, out_path)
        chunk_idx += 1
    print(f"  Wrote {chunk_idx} HDF5 chunks ({n_usable} examples) → {split_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Convert joblib CIR data to MACE-TNP HDF5 format')
    parser.add_argument('--output-dir', required=True,
                        help='Root output directory (will contain train/val/test subdirs)')
    # Pre-split mode
    parser.add_argument('--train-path', default=None,
                        help='Path to training joblib file')
    parser.add_argument('--val-path', default=None,
                        help='Path to validation joblib file')
    parser.add_argument('--test-path', default=None,
                        help='Path to test joblib file')
    # Single-file mode
    parser.add_argument('--input-path', default=None,
                        help='Single joblib file (will be auto-split)')
    parser.add_argument('--train-frac', type=float, default=0.8)
    parser.add_argument('--val-frac',   type=float, default=0.1)
    parser.add_argument('--examples-per-file', type=int, default=128,
                        help='Number of examples per HDF5 chunk (default 128)')
    args = parser.parse_args()

    if args.train_path is not None:
        splits = {}
        for name, path in [('train', args.train_path),
                            ('val',   args.val_path),
                            ('test',  args.test_path)]:
            if path is not None:
                splits[name] = load_joblib(path)
    elif args.input_path is not None:
        dm, x, graph, iv = load_joblib(args.input_path)
        N = dm.shape[0]
        n_train = int(N * args.train_frac)
        n_val   = int(N * args.val_frac)
        splits = {
            'train': (dm[:n_train],               x[:n_train],               graph[:n_train],               iv[:n_train]),
            'val':   (dm[n_train:n_train+n_val],   x[n_train:n_train+n_val],   graph[n_train:n_train+n_val],   iv[n_train:n_train+n_val]),
            'test':  (dm[n_train+n_val:],          x[n_train+n_val:],          graph[n_train+n_val:],          iv[n_train+n_val:]),
        }
    else:
        parser.error('Provide either --train-path/--val-path/--test-path or --input-path')

    for split_name, (dm, x, graph, iv) in splits.items():
        print(f"\nBuilding {split_name} examples (N={dm.shape[0]}) ...")
        examples = build_examples(dm, x, graph, iv)
        convert_split(
            examples,
            os.path.join(args.output_dir, split_name),
            args.examples_per_file,
        )

    # Verification: print shapes from first chunk of the first split
    first_split = next(iter(splits.keys()))
    chunk_path = os.path.join(args.output_dir, first_split, 'chunk_0000.hdf5')
    print(f"\nVerification (first chunk of '{first_split}'):")
    with h5py.File(chunk_path, 'r') as f:
        for k in f:
            print(f"  {k}: {f[k].shape}")
    print(f"\nOutput structure:")
    print(f"  {args.output_dir}/train/chunk_XXXX.hdf5")
    print(f"  {args.output_dir}/val/chunk_XXXX.hdf5")
    print(f"  {args.output_dir}/test/chunk_XXXX.hdf5")


if __name__ == '__main__':
    main()
