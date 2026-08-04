"""
Train MACE-TNP on CIR data, fixing the training-inference mismatch in the
Amortized repo's train_mace_tnp.py.

The mismatch: the Amortized training loop samples a random row from int_data as
the encoder query token, but model.predict() (inference) builds a synthetic
dummy token with only the intervention value placed at the intervened variable
index and zeros elsewhere.  This script uses the dummy-token convention at
training time too, enabled by the intvn_values field written by
convert_data_for_mace_tnp.py.

Model and config classes are imported directly from the Amortized repo —
nothing there is modified.

Usage:
    python train_mace_tnp_cir.py \\
        --data-dir  /home/asr448/TS_effect_estimation/data/MACE/cir_5perscm_5inttraj \\
        --save-path /home/asr448/TS_effect_estimation/models/MACE_TNP/cir_5perscm_5inttraj.pt \\
        --epochs 1000 --batch-size 64 --n-vars 4 --track
"""

import argparse
import glob
import io
import os
import random
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import h5py
import torch
import torch.nn as nn
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal
from torch.utils.data import Dataset, DataLoader
from scipy.special import logsumexp


# ---------------------------------------------------------------------------
# Amortized repo imports (model only — training loop lives here)
# ---------------------------------------------------------------------------

def _setup_amortized_path(repo_path: str):
    comparisons_dir = os.path.join(repo_path, "comparisons")
    for p in [repo_path, comparisons_dir]:
        if p not in sys.path:
            sys.path.insert(0, p)

_AMORTIZED_REPO = os.environ.get(
    "AMORTIZED_REPO",
    "/home/asr448/Amortized_Interventional_Distribution_Estimation",
)
_setup_amortized_path(_AMORTIZED_REPO)

from CITNP.models.causalinferencemodel import CausalInfModelConfig
from mace_tnp_model import JointMoGCausalInferenceModel


# ---------------------------------------------------------------------------
# Dataset — reads intvn_values in addition to the standard CITNP fields
# ---------------------------------------------------------------------------

class CIRFileDataset(Dataset):
    """
    Reads chunked HDF5 files produced by convert_data_for_mace_tnp.py.

    Identical field layout to CITNP's MultipleFileDataset but also exposes
    intvn_values (scalar float32 per example).
    """

    def __init__(self, split_dir: str):
        hdf5_files = sorted(glob.glob(os.path.join(split_dir, "*.hdf5")))
        if not hdf5_files:
            raise FileNotFoundError(f"No HDF5 files in {split_dir}")

        self._obs       = []
        self._int       = []
        self._graphs    = []
        self._idx       = []
        self._vals      = []
        self._counts    = []

        for path in hdf5_files:
            f = h5py.File(path, "r")
            self._obs.append(f["obs_data"])
            self._int.append(f["int_data"])
            self._graphs.append(f["causal_graphs"])
            self._idx.append(f["intvn_indices"])
            self._vals.append(f["intvn_values"])
            self._counts.append(f["variable_counts"])

        self._chunk_size = self._obs[0].shape[0]

    def __len__(self):
        return sum(a.shape[0] for a in self._obs)

    def __getitem__(self, i):
        fc  = i // self._chunk_size
        di  = i %  self._chunk_size
        return (
            self._obs[fc][di],
            self._int[fc][di],
            self._graphs[fc][di],
            int(self._idx[fc][di]),
            float(self._vals[fc][di]),
            int(self._counts[fc][di]),
        )


# ---------------------------------------------------------------------------
# Collate — z-score normalise and build the dummy query token
# ---------------------------------------------------------------------------

def collate_fn(batch):
    """
    Returns: obs_norm, int_norm, graphs, intvn_idx, query_target, var_counts
      obs_norm      : (B, n_obs, D)  z-scored
      int_norm      : (B, n_int, D)  z-scored with obs statistics
      graphs        : (B, D, D)
      intvn_idx     : (B,)  int64
      query_target  : (B, 1, D)  dummy token with normalised intervention value
      var_counts    : (B,)  int64
    """
    obs_list, int_list, graph_list, idx_list, val_list, count_list = zip(*batch)

    obs_np  = np.stack([np.array(x) for x in obs_list]).astype(np.float32)
    int_np  = np.stack([np.array(x) for x in int_list]).astype(np.float32)

    mean = obs_np.mean(axis=1, keepdims=True)   # (B, 1, D)
    std  = obs_np.std(axis=1,  keepdims=True) + 1e-8
    obs_norm = (obs_np - mean) / std
    int_norm = (int_np - mean) / std

    graphs    = np.stack([np.array(x) for x in graph_list]).astype(np.float32)
    intvn_idx = np.array(idx_list,   dtype=np.int64)
    intvn_val = np.array(val_list,   dtype=np.float32)
    var_counts = np.array(count_list, dtype=np.int64)

    B, _, D = obs_np.shape

    # Build dummy query token — same convention as model.predict()
    # Only the intervened variable's slot is filled (normalised); rest are 0.
    dummy = np.zeros((B, 1, D), dtype=np.float32)
    for b in range(B):
        j         = intvn_idx[b]
        v_orig    = intvn_val[b]
        v_mean    = mean[b, 0, j]
        v_std     = std[b,  0, j]
        dummy[b, 0, j] = (v_orig - v_mean) / v_std

    return (
        torch.from_numpy(obs_norm),
        torch.from_numpy(int_norm),
        torch.from_numpy(graphs),
        torch.from_numpy(intvn_idx),
        torch.from_numpy(dummy),
        torch.from_numpy(var_counts),
    )


def collate_fn_raw(batch):
    """Un-normalised version for metric computation."""
    obs_list, int_list, _, idx_list, val_list, _ = zip(*batch)
    obs_np   = np.stack([np.array(x) for x in obs_list]).astype(np.float32)
    int_np   = np.stack([np.array(x) for x in int_list]).astype(np.float32)
    intvn_np = np.array(idx_list, dtype=np.int64)
    val_np   = np.array(val_list, dtype=np.float32)
    return obs_np, int_np, intvn_np, val_np


# ---------------------------------------------------------------------------
# Training / validation loops
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, device, clip_val: float = 1.0) -> float:
    model.train()
    total, n = 0.0, 0
    for obs, int_data, _, intvn_idx, query, _ in loader:
        obs       = obs.to(device, non_blocking=True)
        int_data  = int_data.to(device, non_blocking=True)
        intvn_idx = intvn_idx.to(device, non_blocking=True)
        query     = query.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            out  = model(obs, query, intvn_idx)
            loss = model.calculate_loss(out, int_data)

        if not torch.isfinite(loss):
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_val)
        optimizer.step()
        total += loss.item()
        n += 1
    return total / max(n, 1)


def val_epoch(model, loader, device) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for obs, int_data, _, intvn_idx, query, _ in loader:
            obs       = obs.to(device, non_blocking=True)
            int_data  = int_data.to(device, non_blocking=True)
            intvn_idx = intvn_idx.to(device, non_blocking=True)
            query     = query.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out  = model(obs, query, intvn_idx)
                loss = model.calculate_loss(out, int_data)
            total += loss.item()
            n += 1
    return total / max(n, 1)


# ---------------------------------------------------------------------------
# Metric helpers (copied from Amortized repo, no changes)
# ---------------------------------------------------------------------------

def compute_mmd(X, Y, sigma=1.0):
    def rbf(A, B):
        sq = np.sum((A[:, None] - B[None, :]) ** 2, axis=-1)
        return np.exp(-sq / (2 * sigma ** 2))
    Kxx, Kyy, Kxy = rbf(X, X), rbf(Y, Y), rbf(X, Y)
    n, m = len(X), len(Y)
    return float(
        (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
        + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
        - 2 * Kxy.mean()
    )


def compute_wasserstein(X, Y, epsilon=1e-2, num_iters=100):
    n, m = len(X), len(Y)
    a, b = np.ones(n) / n, np.ones(m) / m
    Xn = np.sum(X ** 2, axis=1, keepdims=True)
    Yn = np.sum(Y ** 2, axis=1, keepdims=True).T
    M  = np.sqrt(np.maximum(Xn + Yn - 2 * X @ Y.T, 0) + 1e-8)
    K  = -M / epsilon
    K -= K.max()
    log_u, log_v = np.zeros(n), np.zeros(m)
    for _ in range(num_iters):
        log_u = np.log(a) - logsumexp(K + log_v[None, :], axis=1)
        log_v = np.log(b) - logsumexp(K.T + log_u[None, :], axis=1)
    return float(np.sum(np.exp(K + log_u[:, None] + log_v[None, :]) * M))


def energy_distance(X, Y):
    def md(A, B):
        return np.mean(np.sqrt(np.sum((A[:, None] - B[None, :]) ** 2, axis=-1)))
    return float(2 * md(X, Y) - md(X, X) - md(Y, Y))


@torch.no_grad()
def compute_val_metrics(model, val_dataset, device, batch_size=32,
                        n_samples=50, max_batches=10):
    model.eval()
    raw_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn_raw, num_workers=0)
    mmd_vals, wsd_vals, energy_vals = [], [], []

    for bi, (obs_np, int_np, intvn_np, val_np) in enumerate(raw_loader):
        if bi >= max_batches:
            break
        B = obs_np.shape[0]
        obs_t   = torch.tensor(obs_np,  dtype=torch.float32, device=device)
        idx_t   = torch.tensor(intvn_np, dtype=torch.long,   device=device)
        val_t   = torch.tensor(val_np,  dtype=torch.float32, device=device)
        pred = model.predict(obs_t, idx_t, intervention_value=val_t,
                             n_samples=n_samples).cpu().numpy()
        for i in range(B):
            mmd_vals.append(compute_mmd(int_np[i], pred[i]))
            wsd_vals.append(compute_wasserstein(int_np[i], pred[i]))
            energy_vals.append(energy_distance(int_np[i], pred[i]))

    return {
        "val/mmd":    float(np.mean(mmd_vals)),
        "val/wsd":    float(np.mean(wsd_vals)),
        "val/energy": float(np.mean(energy_vals)),
    }


@torch.no_grad()
def visualize_distributions(model, val_dataset, device, epoch,
                             batch_size=32, n_examples=8, n_pred=500,
                             save_path=None):
    model.eval()
    raw_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_fn_raw, num_workers=0)
    obs_np, int_np, intvn_np, val_np = next(iter(raw_loader))
    n_examples = min(n_examples, obs_np.shape[0])
    obs_np, int_np = obs_np[:n_examples], int_np[:n_examples]
    intvn_np, val_np = intvn_np[:n_examples], val_np[:n_examples]

    obs_t = torch.tensor(obs_np,  dtype=torch.float32, device=device)
    idx_t = torch.tensor(intvn_np, dtype=torch.long,   device=device)
    val_t = torch.tensor(val_np,  dtype=torch.float32, device=device)
    pred  = model.predict(obs_t, idx_t, intervention_value=val_t,
                          n_samples=n_pred).cpu().numpy()

    fig, axes = plt.subplots(2, n_examples, figsize=(3 * n_examples, 6))
    if n_examples == 1:
        axes = axes[:, None]
    for i in range(n_examples):
        j = int(intvn_np[i])
        rx, ry = int_np[i, :, 0], int_np[i, :, 1]
        px, py = pred[i, :, 0],   pred[i, :, 1]
        xl = (min(rx.min(), px.min()) - 0.5, max(rx.max(), px.max()) + 0.5)
        yl = (min(ry.min(), py.min()) - 0.5, max(ry.max(), py.max()) + 0.5)
        axes[0, i].scatter(rx, ry, s=4, alpha=0.4, color="steelblue", rasterized=True)
        axes[0, i].set(xlim=xl, ylim=yl, title=f"Real do(X{j})", xlabel="v0", ylabel="v1")
        axes[1, i].scatter(px, py, s=4, alpha=0.4, color="darkorange", rasterized=True)
        axes[1, i].set(xlim=xl, ylim=yl, title=f"Pred do(X{j})", xlabel="v0", ylabel="v1")
    fig.suptitle(f"Epoch {epoch}: Real vs Predicted", fontsize=11)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=100, bbox_inches="tight")
    wandb_image = None
    try:
        import wandb
        from PIL import Image as PILImage
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        wandb_image = wandb.Image(PILImage.open(buf).copy(), caption=f"Epoch {epoch}")
        buf.close()
    except ImportError:
        pass
    plt.close(fig)
    return wandb_image


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(model, optimizer, epoch, val_loss, path, config_dict):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    torch.save({
        "epoch":                epoch,
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_loss":             val_loss,
        "config":               config_dict,
    }, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train MACE-TNP on CIR data (fixed query token)")
    parser.add_argument("--data-dir",    required=True)
    parser.add_argument("--save-path",   required=True)
    parser.add_argument("--epochs",      type=int,   default=1000)
    parser.add_argument("--batch-size",  type=int,   default=64)
    parser.add_argument("--lr",          type=float, default=3e-4)
    parser.add_argument("--d-model",     type=int,   default=128)
    parser.add_argument("--num-heads",   type=int,   default=4)
    parser.add_argument("--num-encoder-layers", type=int, default=4)
    parser.add_argument("--num-mixture-components", type=int, default=24)
    parser.add_argument("--n-vars",      type=int,   default=4)
    parser.add_argument("--amortized-repo", type=str, default=_AMORTIZED_REPO)
    parser.add_argument("--track",       action="store_true")
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    _setup_amortized_path(args.amortized_repo)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    if args.track:
        import wandb
        run_name = os.path.splitext(os.path.basename(args.save_path))[0]
        wandb.init(project="mace-tnp-cir", name=run_name, config=vars(args))

    print("Loading datasets ...", flush=True)
    train_ds = CIRFileDataset(os.path.join(args.data_dir, "train"))
    val_ds   = CIRFileDataset(os.path.join(args.data_dir, "val"))
    print(f"  train={len(train_ds)}  val={len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)

    config = CausalInfModelConfig(
        d_model=args.d_model,
        emb_depth=2,
        dim_feedforward=args.d_model * 4,
        nhead=args.num_heads,
        dropout=0.0,
        num_layers_encoder=args.num_encoder_layers,
        num_nodes=args.n_vars,
        num_mixture_components=args.num_mixture_components,
        sample_attn_mode="MHCA",
        linear_attention=False,
        mean_loss_across_samples=True,
        device=str(device),
        dtype="float32",
    )
    config_dict = {
        "d_model": args.d_model, "num_heads": args.num_heads,
        "num_encoder_layers": args.num_encoder_layers,
        "num_mixture_components": args.num_mixture_components,
        "n_vars": args.n_vars,
    }

    model = JointMoGCausalInferenceModel(config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}", flush=True)
    if device.type == "cuda":
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val, best_path = float("inf"), args.save_path.replace(".pt", "_best.pt")
    print(f"Training for {args.epochs} epochs ...", flush=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_loss   = val_epoch(model, val_loader, device)
        scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:4d}/{args.epochs}  "
                  f"train_nll={train_loss:.4f}  val_nll={val_loss:.4f}", flush=True)

        log_dict = {"train/nll": train_loss, "val/nll": val_loss,
                    "lr": scheduler.get_last_lr()[0]}

        if epoch % 50 == 0 or epoch == 1:
            dist_metrics = compute_val_metrics(model, val_ds, device,
                                               batch_size=args.batch_size)
            log_dict.update(dist_metrics)
            print(f"            mmd={dist_metrics['val/mmd']:.4f}  "
                  f"wsd={dist_metrics['val/wsd']:.4f}  "
                  f"energy={dist_metrics['val/energy']:.4f}", flush=True)
            vis_png = args.save_path.replace(".pt", "_dist.png")
            wandb_image = visualize_distributions(
                model, val_ds, device, epoch,
                batch_size=args.batch_size,
                n_examples=min(8, args.batch_size),
                save_path=vis_png,
            )
            if wandb_image is not None:
                log_dict["val/distribution_2d"] = wandb_image

        if args.track:
            import wandb
            wandb.log(log_dict, step=epoch)

        latest_path = args.save_path.replace(".pt", "_latest.pt")
        save_checkpoint(model, optimizer, epoch, val_loss, latest_path, config_dict)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, best_path, config_dict)

    save_checkpoint(model, optimizer, args.epochs, val_loss, args.save_path, config_dict)
    print(f"\nDone. Best val NLL: {best_val:.4f} → {best_path}", flush=True)
    if args.track:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
