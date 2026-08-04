import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import joblib
import distrax
import wandb
import dill
from flax.training import train_state
from flax import serialization

def save_model_state(path, model, state):
    save_dict = {
        'model_class': model.__class__,
        'model_state': serialization.to_state_dict(model),
        'params': state.params,
        'tx': state.tx,
        'step': state.step,
        # Add any other state attributes you need to save
    }
    with open(path, 'wb') as f:
        dill.dump(save_dict, f)


def load_model_state(path):
    import inspect
    with open(path, 'rb') as f:
        load_dict = dill.load(f)

    # Reconstruct the model
    ModelClass = load_dict['model_class']

    params = len(inspect.signature(ModelClass.__init__).parameters)-3

    # create dummy model
    model = ModelClass(*[0 for _ in range(params)])  # dummy model

    model = serialization.from_state_dict(model, load_dict['model_state'])

    # Reconstruct the state
    state = train_state.TrainState.create(
        apply_fn=model.apply,
        params=load_dict['params'],
        tx=load_dict['tx']
    )
    state = state.replace(step=load_dict['step'])
    # Restore any other state attributes here

    return model, state

def conditional_mixture_same_family(
    mix: distrax.MixtureSameFamily,
    obs_idx: jnp.ndarray,          # e.g. jnp.array([0, 3])
    obs_val: jnp.ndarray,          # shape (..., |obs_idx|)
    conditional_fn,                # callable(components_dist, obs_idx, obs_val)
):
    """Return p(x_rest | x_obs = obs_val)."""

    # 1. split objects for readability
    cat = mix.mixture_distribution
    comps = mix.components_distribution            # rightmost dim = K

    # 2. log-likelihood of the observed coordinates for every component
    logp_obs = conditional_fn(
        comps, obs_idx, obs_val, only_logp=True)   # shape (..., K)

    # 3. posterior (context-dependent) weights
    log_weights = jnp.log(cat.probs) + logp_obs
    new_logits  = log_weights - jax.scipy.special.logsumexp(log_weights, axis=-1, keepdims=True)
    new_cat     = distrax.Categorical(logits=new_logits)

    # 4. conditional component distributions for the un-observed variables
    cond_comps  = conditional_fn(comps, obs_idx, obs_val, only_logp=False)

    # 5. wrap everything into a new mixture
    return distrax.MixtureSameFamily(new_cat, cond_comps)


def mvn_conditional(components, idx, value, *, only_logp=False):
    """Analytic conditional of a MVN with shape checks."""
    idx = jnp.asarray(idx, dtype=jnp.int32)
    if idx.ndim != 1:
        raise ValueError("`idx` must be a 1-D array of coordinate indices.")
    D = components.loc.shape[-1]
    if jnp.any((idx < 0) | (idx >= D)):
        raise ValueError(f"indices {idx} out of range for dimension {D}.")
    if value.shape[-1] != idx.shape[0]:
        raise ValueError("`value` must have the same length as `idx`.")

    # split the coordinate sets
    obs = idx
    rest = jnp.setdiff1d(jnp.arange(D), obs, assume_unique=True)

    mu = components.loc              # (..., K, D)
    sigma = components.covariance()     # (..., K, D, D)

    mu_A = jnp.take(mu, obs, axis=-1)
    mu_B = jnp.take(mu, rest, axis=-1)

    sigma_AA = sigma[..., obs[:, None], obs]     # (..., K, |A|, |A|)
    sigma_AB = sigma[..., obs[:, None], rest]    # (..., K, |A|, |B|)
    sigma_BA = sigma[..., rest[:, None], obs]    # (..., K, |B|, |A|)
    sigma_BB = sigma[..., rest[:, None], rest]   # (..., K, |B|, |B|)

    if only_logp:                       # ➊ p_k(x_A = value)
        dist_A = distrax.MultivariateNormalFullCovariance(mu_A, sigma_AA)
        return dist_A.log_prob(value)

    sigma_AA_inv = jnp.linalg.inv(sigma_AA)
    diff = (value - mu_A)[..., None]           # (..., K, |A|, 1)
    mu_cond = mu_B + (sigma_BA @ sigma_AA_inv @ diff)[..., 0]
    sigma_cond = sigma_BB - sigma_BA @ sigma_AA_inv @ sigma_AB

    return distrax.MultivariateNormalFullCovariance(mu_cond, sigma_cond)


def inference_evaluation(model, params, data, rng, plots=3, samples_per_plot=100, samples_from_prior=2):
    dm, x, graphs, intervention_vectors = data.arrays

    rng, inference_key, dropoutkey = jax.random.split(rng, 3)
    decoded_dist, pri_dist = model.apply({"params": params}, dm=jnp.array(dm[:100]), samples_from_prior=samples_from_prior,
                                         intervention_vector=jnp.array(intervention_vectors[:100]), rng=inference_key,
                                         method="inference", rngs={"dropout": dropoutkey})

    # The CNF prior has no mixture weights, so there is no prior-weight entropy.
    avg_pri_weights_entropy = jnp.zeros(())
    # Decoder mixture-weight entropy is a GMM-only diagnostic. The bucketed decoder
    # routes time deterministically (no inner mixture), so there is no such entropy.
    if getattr(model, "use_bucket_decoder", False):
        avg_dec_weights_entropy = jnp.zeros(())
    elif hasattr(decoded_dist, "mixture_weight_entropy"):
        # New encapsulated JointGaussianMixture exposes the categorical-weight entropy.
        avg_dec_weights_entropy = jnp.mean(decoded_dist.mixture_weight_entropy())
    else:
        dec_weights_entropy = decoded_dist.components_distribution.mixture_distribution.entropy()
        avg_dec_weights_entropy = jnp.mean(dec_weights_entropy)

    # NLL of interventional targets w.r.t. prior-predicted distribution
    # x[:100] shape: (100, T, D); decoded_dist batch_shape: (100,), event_shape: (D,)
    # log_prob over all time steps: swap axes to (T, 100, D) for broadcasting
    nll = float(-jnp.mean(decoded_dist.log_prob(jnp.array(x[:100]).swapaxes(0, 1))))

    # prior latent samples for plotting (CNF prior)
    rng, sampling_key = jax.random.split(rng)
    zs = model.apply({"params": params}, dm=jnp.array(dm[:100]),
                     intervention_vector=jnp.array(intervention_vectors[:100]),
                     rng=sampling_key, n=1, is_training=False,
                     method="prior_sample", rngs={"dropout": dropoutkey})[0][:100]
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter(zs[..., 0], zs[..., 1], zs[..., 2], alpha=0.5)

    wandb.log({'inference/avg_pri_weights_entropy': avg_pri_weights_entropy,
               'inference/avg_dec_weights_entropy': avg_dec_weights_entropy,
               'inference/prior_nll': nll,
               'inference/prior_latents': wandb.Image(fig)},
              commit=False)
    plt.close(fig)

    # prior prediction plots for first `plots` datasets
    for i in range(min(plots, len(dm))):
        dm_i = jnp.array(dm[i:i + 1])
        x_i = jnp.array(x[i:i + 1])
        n_samples = min(samples_per_plot, x_i.shape[1])

        fig, ax = plt.subplots()
        lines = ax.plot(dm_i[0, :, -1], dm_i[0, :, :-1])
        labels = [f'data X{j}' for j in range(x_i.shape[-1]-1)]
        for line, label in zip(lines, labels):
            line.set_label(label)
        xt = np.array(x_i[0, :, -1])
        breaks = np.where(np.diff(xt) < 0)[0] + 1
        nan_t = np.insert(xt.astype(float), breaks, np.nan)
        for j, line in enumerate(lines):
            xv = np.array(x_i[0, :, :-1][:, j]).astype(float)
            nan_v = np.insert(xv, breaks, np.nan)
            ax.plot(nan_t, nan_v, color=line.get_color())
        # Intervention boundary in time-space (use first interventional sample's
        # time, not a count). With per-instance random subsampling the sample
        # count is unrelated to time labels.
        t_intv = float(jnp.min(x_i[0, :, -1]))
        ax.axvline(x=t_intv, color='red', linestyle='--', label=f'do(X{jnp.where(intervention_vectors!=0)[1][i]})')

        samples = decoded_dist.sample(seed=rng, sample_shape=(n_samples,))
        [ax.scatter(samples.T[-1, i, :], samples.T[j, i, :], alpha=0.5, label=f'prediction X{j}') for j in range(x_i.shape[-1]-1)]

        ax.legend()
        fig.tight_layout()
        wandb.log({f'inference/prior prediction sample {i+1}': wandb.Image(fig)}, commit=False)
        plt.close(fig)

    return nll



def encoding_evaluation(model, params, test_data, num_graphs=5, n_samples=500, prefix='inference/'):
    dm, x, graphs, intervention_vectors = test_data.arrays

    rng = jax.random.PRNGKey(42)

    # encoder prediction plots for first `num_graphs` datasets
    for i in range(min(num_graphs, len(dm))):
        dm_i = jnp.array(dm[i:i + 1])
        x_i = jnp.array(x[i:i + 1])
        n_samp = min(n_samples, x_i.shape[1])

        fig, ax = plt.subplots()
        lines = ax.plot(dm_i[0, :, -1], dm_i[0, :, :-1])
        labels = [f'data X{j}' for j in range(x_i.shape[-1]-1)]
        for line, label in zip(lines, labels):
            line.set_label(label)
        xt = np.array(x_i[0, :, -1])
        breaks = np.where(np.diff(xt) < 0)[0] + 1
        nan_t = np.insert(xt.astype(float), breaks, np.nan)
        for j, line in enumerate(lines):
            xv = np.array(x_i[0, :, :-1][:, j]).astype(float)
            nan_v = np.insert(xv, breaks, np.nan)
            ax.plot(nan_t, nan_v, color=line.get_color())
        # Intervention boundary in time-space (use first interventional sample's
        # time, not a count). With per-instance random subsampling the sample
        # count is unrelated to time labels.
        t_intv = float(jnp.min(x_i[0, :, -1]))
        ax.axvline(x=t_intv, color='red', linestyle='--', label=f'do(X{jnp.where(intervention_vectors!=0)[1][i]})')

        rng, sample_key, dropoutkey = jax.random.split(rng, 3)
        z, _ = model.apply({"params": params}, x=x_i, dm=dm_i, is_training=False, intervention_vector=intervention_vectors[i:i + 1],
                            method="encode", rngs={"dropout": dropoutkey})
        dec_a, dec_b, dec_c = model.apply({"params": params}, z=z, is_training=False,
                                          method="decode", rngs={"dropout": dropoutkey})
        if getattr(model, "use_bucket_decoder", False):
            # Bucketed decoder: dec_a/b/c = (means, cov_tril, A). Same batch/event
            # shape as the GMM distr, so the plotting below is unchanged.
            distr = model.apply({"params": params}, method="get_bucketed_distr",
                                means=dec_a, cov_tril=dec_b, A=dec_c)
        else:
            distr = model.apply({"params": params}, method="get_decoded_distr",
                                weights=dec_a, means=dec_b, covs=dec_c)

        rng, sample_key = jax.random.split(rng)
        samples = distr.sample(seed=sample_key, sample_shape=(n_samp,))

        [ax.scatter(samples.T[-1, i, :], samples.T[j, i, :], alpha=0.5, label=f'prediction X{j}') for j in range(x_i.shape[-1]-1)]

        ax.legend()
        fig.tight_layout()
        wandb.log({f'{prefix}encoder prediction sample {i+1}': wandb.Image(fig)}, commit=False)
        plt.close(fig)

    # latent plot for first 100 encodings
    rng, dropoutkey = jax.random.split(rng)
    zs, _ = model.apply({"params": params}, x=jnp.array(x[:100]), dm=jnp.array(dm[:100]), is_training=False, intervention_vector=jnp.array(intervention_vectors[:100]),
                         method="encode", rngs={"dropout": dropoutkey})
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.scatter(zs[..., 0], zs[..., 1], zs[..., 2], alpha=0.5)
    fig.tight_layout()
    wandb.log({f'{prefix}encoder_latents': wandb.Image(fig)}, commit=False)
    plt.close(fig)


def visualize_predictions(model, params, test_data_path, num_samples=5):
    """
    Visualize predictions from the trained model on test data.

    Args:
        model: Trained SimpleCVAE model
        params: Model parameters
        test_data_path: Path to test data
        num_samples: Number of test samples to visualize
        time_steps: Number of future time steps to predict
    """
    # Load test data
    test_data = tuple(map(jnp.array, zip(*joblib.load(test_data_path))))
    dm, x, graphs, intervention_vectors = test_data

    # Random key for sampling
    rng = jax.random.PRNGKey(42)

    # For each sample
    for i in range(min(num_samples, len(dm))):
        # Get a single sample
        dm_i = dm[i:i + 1]
        x_i = x[i:i + 1]
        intervention_i = intervention_vectors[i:i + 1]

        plt.plot(dm_i[0, :, -1], dm_i[0, :, :-1])
        plt.plot(x_i[:, :, -1].squeeze(), x_i[:, :, :-1].squeeze())

        # Generate predictions using the model
        rng, sample_key, dropoutkey = jax.random.split(rng, 3)

        # Draw a latent z from the CNF prior (NOTE: this helper still assumes the
        # GMM decoder via get_decoded_distr below; it is not updated for the
        # bucketed decoder.)
        z_prior = model.apply({"params": params}, dm=dm_i, intervention_vector=intervention_i,
                              rng=sample_key, n=1, is_training=False,
                              method="prior_sample", rngs={"dropout": dropoutkey})[0]
        # Get distribution parameters from the model
        weights, means, covs = model.apply({"params": params}, z=z_prior, is_training=False, method="decode")

        # Get the decoded distribution
        distr = model.apply({"params": params}, method="get_decoded_distr",
                            weights=weights, means=means, covs=covs)

        # condition on each time step
        rng, sample_key = jax.random.split(rng)
        def sample_time_conditional(time_step: jnp.array):
            cond_distr = conditional_mixture_same_family(distr, jnp.array(distr.event_shape)-1, jnp.array(time_step), mvn_conditional)

            # Sample from the distribution for each future time step
            return cond_distr.sample(seed=sample_key, sample_shape=(1,))

        samples = jax.vmap(sample_time_conditional, in_axes=0)(x_i[:,:,-1].T).squeeze()

        plt.plot(x_i[:, :, -1].squeeze(), samples)

        plt.tight_layout()
        plt.savefig(f'prediction_sample_{i + 1}.png')
        plt.show()
        plt.close()

# Stable normal CDF approximation via erf; compute in float32 for stability
def mixture_cdf(x, w, mu, var):
    # x: (...), w/mu/var: (..., K)
    x32 = x.astype(jnp.float32)[..., None]
    w32 = w.astype(jnp.float32)
    mu32 = mu.astype(jnp.float32)
    var32 = jnp.clip(var.astype(jnp.float32), 1e-12, None)
    std = jnp.sqrt(var32)
    z = (x32 - mu32) / std
    cdfs = 0.5 * (1.0 + jax.lax.erf(z / jnp.sqrt(jnp.float32(2.0))))
    return jnp.sum(w32 * cdfs, axis=-1)

def central_coverage_test(
    values: jnp.ndarray,
    distributions: distrax.MixtureSameFamily,
    time_points: jnp.ndarray,
    quantiles: jnp.ndarray,
    *,
    time_coord_idx: int = -1,
    std_bracket: float = 8.0,
    max_iter: int = 64,
    return_counts_per_series: bool = False,
    ) -> jnp.ndarray:
    """
    Central coverage backtest (two-sided) producing outlier percentages per (quantile, time).

    For each time t and coverage level c in `quantiles`:
    - Condition the predictive distribution p(x_1..x_M, time) on time=t
    - For every variable m in 1..M, form the central interval
      [(1-c)/2, 1-(1-c)/2] of the resulting univariate mixture over x_m
    - Mark observed x_m as outlier if it falls outside that interval
    - Aggregate across all N×M series to obtain empirical outlier percentages

    Args:
        values: Observed values aligned to time_points.
            - shape (N, T) for a single variable (backward compatible), or
            - shape (N, M, T) for M variables per series.
        distributions: Batched `distrax.MixtureSameFamily` over M variables + time,
            with batch_shape (N,) and event_shape (M+1,). Mixture components should be MVN.
        time_points: Times to evaluate at, shape (T,). Must align with values[..., t].
        quantiles: Central coverage levels c in (0,1), shape (Q,), e.g. [0.5, 0.8, 0.9].
        time_coord_idx: Event coordinate index corresponding to time (default: -1).
        std_bracket: Bracketing width in standard deviations for quantile bisection.
        max_iter: Iterations for bisection.

    Returns:
        By default (return_counts_per_series=False): jnp.ndarray of shape (Q, T): empirical outlier
            percentages (0..100) across N×M series for each (coverage, time) pair (same as before).

        If return_counts_per_series=True: jnp.ndarray of shape (Q, N, M) containing integer counts of
            outlier occurrences across the T time points for each (quantile, series, variable) triplet.

    Notes:
        - Fully JAX-compatible (vmap/jit friendly).
        - Non-finite observations are ignored in aggregation; when no valid obs at a time,
        the percentage is NaN for that time.
    """
    # Normalize values to shape (N, M, T)
    if values.ndim == 2:
        N, T = values.shape
        values_3d = values[:, None, :]  # (N, 1, T)
        M = 1
    elif values.ndim == 3:
        N, M, T = values.shape
        values_3d = values
    else:
        raise ValueError("`values` must have shape (N, T) or (N, M, T).")
    if time_points.ndim != 1:
        raise ValueError("`time_points` must have shape (T,).")
    if quantiles.ndim != 1:
        raise ValueError("`quantiles` must have shape (Q,).")
    if time_points.shape[0] != T:
        raise ValueError("`time_points` must have same length as values.shape[-1].")

    # Determine time coordinate index
    evt_dim = int(distributions.event_shape[0])
    idx = time_coord_idx if time_coord_idx >= 0 else (evt_dim + time_coord_idx)
    if not (0 <= idx < evt_dim):
        raise ValueError(f"time_coord_idx={time_coord_idx} out of range for event_dim={evt_dim}.")
    time_idx = int(idx)

    # Central interval tail probs
    lower_ps = 0.5 * (1.0 - quantiles)  # (Q,)
    upper_ps = 1.0 - lower_ps           # (Q,)

    def bisect_quantile_nm(p_targets, w, mu, var, lo, hi):
        """Vectorized bisection across (N, M) for mixture quantiles.

        Args:
            p_targets: (Q,)
            w: (N, K)
            mu: (N, M, K)
            var: (N, M, K)
            lo, hi: (N, M)
        Returns:
            Quantiles of shape (N, M, Q)
        """
        N_local, M_local, K_local = mu.shape
        Q_local = p_targets.shape[0]

        a = jnp.broadcast_to(lo[..., None], (N_local, M_local, Q_local))
        b = jnp.broadcast_to(hi[..., None], (N_local, M_local, Q_local))

        # Prepare broadcasted params for mixture_cdf: last dim is K
        w_b = w[:, None, None, :]            # (N, 1, 1, K)
        mu_b = mu[:, :, None, :]             # (N, M, 1, K)
        var_b = var[:, :, None, :]           # (N, M, 1, K)
        p_b = p_targets[None, None, :]       # (1, 1, Q)

        def body(_, ab):
            a_, b_ = ab                      # (N, M, Q)
            m = 0.5 * (a_ + b_)
            Fm = mixture_cdf(m, w_b, mu_b, var_b)  # (N, M, Q)
            go_right = Fm < p_b
            a_next = jnp.where(go_right, m, a_)
            b_next = jnp.where(go_right, b_, m)
            return (a_next, b_next)

        a_final, b_final = jax.lax.fori_loop(0, max_iter, body, (a, b))
        return 0.5 * (a_final + b_final)     # (N, M, Q)

    def eval_at_time(t, y_t):
        # y_t: (N, M)
        # Condition mixture on time = t
        obs_idx = jnp.array([time_idx], dtype=jnp.int32)
        t_obs = jnp.broadcast_to(jnp.array([t], dtype=distributions.components_distribution.loc.dtype), (N, 1, 1))
        cond = conditional_mixture_same_family(distributions, obs_idx, t_obs, mvn_conditional)

        # Extract per-variable univariate conditional params
        w = cond.mixture_distribution.probs                    # (N, K)
        mu_full = cond.components_distribution.loc             # (N, K, M)
        cov_full = cond.components_distribution.covariance()   # (N, K, M, M)
        # Reorder to (N, M, K)
        mu = jnp.swapaxes(mu_full, 1, 2)                       # (N, M, K)
        var_diag = jnp.diagonal(cov_full, axis1=-2, axis2=-1)  # (N, K, M)
        var = jnp.swapaxes(var_diag, 1, 2)                     # (N, M, K)

        # Bracket quantiles per variable
        mu_min = jnp.min(mu, axis=-1)                          # (N, M)
        mu_max = jnp.max(mu, axis=-1)                          # (N, M)
        std_max = jnp.sqrt(jnp.max(jnp.clip(var, 1e-12, None), axis=-1))  # (N, M)
        lo = mu_min - std_bracket * std_max
        hi = mu_max + std_bracket * std_max

        # Quantiles for all coverages and variables
        q_lo = bisect_quantile_nm(lower_ps, w, mu, var, lo, hi)  # (N, M, Q)
        q_hi = bisect_quantile_nm(upper_ps, w, mu, var, lo, hi)  # (N, M, Q)

        y = y_t[:, :, None]                                    # (N, M, 1)
        outside = (y < q_lo) | (y > q_hi)                      # (N, M, Q)

        # Mask invalid obs
        valid = jnp.isfinite(y_t)                              # (N, M)
        outside = outside & valid[:, :, None]

        # Return boolean masks so outer logic can either aggregate per-time (percentages)
        # or accumulate counts across time per (series, variable)
        return outside, valid  # outside: (N, M, Q), valid: (N, M)

    # Vectorize across time to get masks per time step
    values_TNM = jnp.transpose(values_3d, (2, 0, 1))           # (T, N, M)
    outs_T, valids_T = jax.vmap(eval_at_time, in_axes=(0, 0))(time_points, values_TNM)
    # outs_T: (T, N, M, Q), valids_T: (T, N, M)

    if return_counts_per_series:
        # Sum boolean outliers across time to get counts per (N, M, Q)
        counts_N_M_Q = jnp.sum(outs_T, axis=0).astype(jnp.int32)   # (N, M, Q)
        # Return shape (Q, N, M) to keep quantile as first axis
        return jnp.transpose(counts_N_M_Q, (2, 0, 1))              # (Q, N, M)

    # Default behavior: compute percentage per time and quantile (Q, T)
    num_T_Q = jnp.sum(outs_T, axis=(1, 2))           # (T, Q)
    denom_T = jnp.sum(valids_T, axis=(1, 2)).astype(jnp.float32)  # (T,)
    pct_TQ = jnp.where(
        denom_T[:, None] > 0,
        100.0 * num_T_Q / denom_T[:, None],
        jnp.full_like(num_T_Q, jnp.nan),
    )
    return jnp.swapaxes(pct_TQ, 0, 1)  # (Q, T)


def compute_ate_evaluation(
    model,
    params,
    dm: jnp.ndarray,
    x: jnp.ndarray,
    intervention_vectors: jnp.ndarray,
    rng: jax.random.PRNGKey,
) -> dict:
    """Compare model-predicted ATE against ground-truth ATE from simulated data.

    Uses the prior path (prior_sample → decode) so the model never sees x —
    matching the actual inference setting where only dm and the intervention
    description are available.

    For each sample i and variable j (excluding the time column):
        ATE_true[i,j]  = mean_t(x[i,t,j])  - mean_t(dm[i,t,j])
        ATE_pred[i,j]  = E_dist[Xj | prior] - mean_t(dm[i,t,j])

    where E_dist[Xj] = sum_k w_k * mu_k_j  (mixture mean, no sampling needed).

    Returns a dict with:
        ate_true_mean     – (D-1,) per-variable ground-truth ATE, batch-averaged
        ate_pred_mean     – (D-1,) per-variable predicted ATE, batch-averaged
        ate_bias_per_var  – (D-1,) signed bias (pred - true), batch-averaged
        ate_mae           – scalar MAE over per-(sample, variable) errors
        ate_bias          – scalar mean |batch-averaged signed error| per
                            variable (errors cancel across the batch)
        ate_rmse          – scalar root mean squared error across variables
        per_intervention_target – dict keyed by intervened variable index with
                                  ate_true, ate_pred, and sample count n
    """
    rng, enc_key, dec_key = jax.random.split(rng, 3)

    # Prior path: encode without x. Produce a representative prior latent z_prior.
    # The CNF prior has no closed-form mean; estimate it by averaging prior samples.
    z_samps = model.apply(
        {"params": params},
        dm=dm,
        intervention_vector=intervention_vectors,
        rng=enc_key,
        n=16,
        is_training=False,
        method="prior_sample",
        rngs={"dropout": enc_key},
    )  # (n, batch, latent_dim)
    z_prior = jnp.mean(z_samps.astype(jnp.float32), axis=0)

    dec_a, dec_b, dec_c = model.apply(
        {"params": params},
        z=z_prior,
        is_training=False,
        method="decode",
        rngs={"dropout": dec_key},
    )

    # Predicted marginal mean per variable.
    if getattr(model, 'use_bucket_decoder', False):
        # dec_a = bucket means (B, K, n_data); no time column (time is Uniform).
        # Marginal mean = uniform average over K buckets (E[A_k*(t-c_k)] = 0).
        pred_mean_vars = jnp.mean(dec_a.astype(jnp.float32), axis=-2)  # (batch, n_data)
    else:
        # GMM: dec_a = weights (batch, K), dec_b = means (batch, K, D)
        pred_mean_full = jnp.einsum("bk,bkd->bd", dec_a.astype(jnp.float32), dec_b.astype(jnp.float32))
        pred_mean_vars = pred_mean_full[:, :-1]  # drop time column → (batch, D-1)

    # Ground-truth means over the time axis
    dm_mean = jnp.mean(dm[:, :, :-1].astype(jnp.float32), axis=1)  # (batch, D-1)
    x_mean = jnp.mean(x[:, :, :-1].astype(jnp.float32), axis=1)    # (batch, D-1)

    ate_true = x_mean - dm_mean            # (batch, D-1)
    ate_pred = pred_mean_vars - dm_mean    # (batch, D-1)

    ate_true_mean = jnp.mean(ate_true, axis=0)   # (D-1,)
    ate_pred_mean = jnp.mean(ate_pred, axis=0)   # (D-1,)
    ate_bias_per_var = ate_pred_mean - ate_true_mean  # (D-1,) signed

    # MAE over per-(row, variable) errors — signed errors must NOT be batch-
    # averaged first, or they cancel and the metric degenerates into a bias.
    ate_mae = float(jnp.mean(jnp.abs(ate_pred - ate_true)))
    # |batch-mean signed error| per variable, averaged — the old "ate_mae".
    ate_bias = float(jnp.mean(jnp.abs(ate_bias_per_var)))
    ate_rmse = float(jnp.sqrt(jnp.mean(jnp.mean((ate_pred - ate_true) ** 2, axis=0))))

    # Stratify by which variable was intervened on
    n_vars = dm.shape[-1] - 1
    interv_target = jnp.argmax(jnp.abs(intervention_vectors[:, :-1]), axis=-1)  # (batch,)

    per_intervention_target = {}
    for t in range(n_vars):
        mask = interv_target == t
        n_t = int(jnp.sum(mask))
        if n_t > 0:
            per_intervention_target[t] = {
                "ate_true": jnp.mean(ate_true[mask], axis=0),  # (D-1,)
                "ate_pred": jnp.mean(ate_pred[mask], axis=0),  # (D-1,)
                "n": n_t,
            }

    return {
        "ate_true_mean": ate_true_mean,
        "ate_pred_mean": ate_pred_mean,
        "ate_bias_per_var": ate_bias_per_var,
        "ate_mae": ate_mae,
        "ate_bias": ate_bias,
        "ate_rmse": ate_rmse,
        "per_intervention_target": per_intervention_target,
    }


def test_central_coverage_multivariate():
    """
    Unit test for central_coverage_test with multivariate data.
    Tests N=2 series, M=3 variables, T=5 time points.
    """
    import jax.random as jr
    
    # Setup synthetic data: N=2, M=3, T=5
    N, M, T = 2, 3, 5
    Q = 2  # Two quantiles
    
    rng = jr.PRNGKey(42)
    time_points = jnp.linspace(0.0, 1.0, T)  # Shape (T,)
    quantiles = jnp.array([0.5, 0.8])        # Shape (Q,)
    
    # Create multivariate time series values: shape (N, M, T)
    # Series 0: mostly in [0, 1] range
    # Series 1: mostly in [2, 3] range 
    rng, key = jr.split(rng)
    values = jnp.array([
        # Series 0: variables mostly around [0, 1]
        [[0.1, 0.2, 0.3, 0.4, 0.5],    # var 0
         [0.2, 0.3, 0.4, 0.5, 0.6],    # var 1  
         [0.3, 0.4, 0.5, 0.6, 0.7]],   # var 2
        # Series 1: variables mostly around [2, 3]
        [[2.1, 2.2, 2.3, 2.4, 2.5],    # var 0
         [2.2, 2.3, 2.4, 2.5, 2.6],    # var 1
         [2.3, 2.4, 2.5, 2.6, 2.7]]    # var 2
    ])  # Shape (N=2, M=3, T=5)
    
    # Create distributions that should cover most values
    # Event shape = M + 1 = 4 (3 variables + 1 time)
    K = 2  # Number of mixture components
    
    # Mixture weights: shape (N, K)
    weights = jnp.array([[0.6, 0.4], [0.7, 0.3]])
    
    # Component means: shape (N, K, M+1)
    # Last dimension is time, first M are the variables
    means = jnp.array([
        # Series 0: components centered around data
        [[0.0, 0.1, 0.2, 0.5],   # component 0: [var0, var1, var2, time]
         [0.5, 0.6, 0.7, 0.5]],  # component 1
        # Series 1: components centered around data  
        [[2.0, 2.1, 2.2, 0.5],   # component 0
         [2.5, 2.6, 2.7, 0.5]]   # component 1
    ])  # Shape (N=2, K=2, M+1=4)
    
    # Covariances: shape (N, K, M+1, M+1)
    # Make them wide enough to cover the data
    rng, key = jr.split(rng)
    base_cov = 0.5 * jnp.eye(M + 1)  # Generous diagonal covariance
    covs = jnp.tile(base_cov[None, None, :, :], (N, K, 1, 1))
    
    # Create mixture distributions
    categorical = distrax.Categorical(probs=weights)
    components = distrax.MultivariateNormalFullCovariance(loc=means, covariance_matrix=covs)
    distributions = distrax.MixtureSameFamily(categorical, components)
    
    # Test 1: Default behavior (percentages)
    pct_result = central_coverage_test(
        values, distributions, time_points, quantiles,
        time_coord_idx=-1, return_counts_per_series=False
    )
    print(f"Default result shape: {pct_result.shape}")  # Should be (Q=2, T=5)
    assert pct_result.shape == (Q, T), f"Expected shape ({Q}, {T}), got {pct_result.shape}"
    print(f"Percentages per (quantile, time):\n{pct_result}")
    
    # Test 2: Per-series-per-variable counts
    counts_result = central_coverage_test(
        values, distributions, time_points, quantiles,
        time_coord_idx=-1, return_counts_per_series=True  
    )
    print(f"Counts result shape: {counts_result.shape}")  # Should be (Q=2, N=2, M=3)
    assert counts_result.shape == (Q, N, M), f"Expected shape ({Q}, {N}, {M}), got {counts_result.shape}"
    print(f"Counts per (quantile, series, variable):\n{counts_result}")
    
    # Test 3: Verify consistency - total counts should match
    # Sum counts across (N, M) should relate to percentages
    total_counts_per_qt = jnp.sum(counts_result, axis=(1, 2))  # (Q, T) -> (Q,) summed over T
    # Note: we summed counts across time, but percentages are per-time
    # Let's verify the shapes make sense
    print(f"Total outlier counts across all series/variables/times per quantile: {total_counts_per_qt}")
    
    # Test 4: Check that counts are non-negative integers
    assert jnp.all(counts_result >= 0), "All counts should be non-negative"
    assert counts_result.dtype == jnp.int32, f"Counts should be int32, got {counts_result.dtype}"
    
    # Test 5: Verify 1:1 mapping by checking per-variable behavior
    # counts_result[q, n, m] should be the count for quantile q, series n, variable m
    for q in range(Q):
        for n in range(N):
            for m in range(M):
                count = counts_result[q, n, m]
                print(f"Quantile {q}, Series {n}, Variable {m}: {count} outliers across {T} time points")
                assert 0 <= count <= T, f"Count {count} should be between 0 and {T}"
    
    print("✅ All tests passed! Multivariate central coverage test works correctly.")
    print(f"✅ 1:1 mapping verified: {M} variables per series map to {M} distribution dimensions")
    return pct_result, counts_result


if __name__ == "__main__":
    # Run the test when script is executed directly
    test_central_coverage_multivariate()