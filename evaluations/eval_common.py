"""
Shared evaluation helpers for eval_ours.py and eval_activa.py.

These helpers are model-agnostic: they operate on a `distrax.MixtureSameFamily`
returned from a model's inference path and on raw data arrays.
"""

from typing import Sequence
import functools
import os

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp as scipy_logsumexp

_TS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_central_coverage_test_fn = None  # loaded lazily


def _get_central_coverage_test():
    """Load central_coverage_test from our utils.py regardless of sys.path ordering."""
    global _central_coverage_test_fn
    if _central_coverage_test_fn is not None:
        return _central_coverage_test_fn
    import importlib.util, sys
    # Temporarily put our project dir first so utils.py's own imports (e.g. models)
    # resolve to our versions, not any other repo on sys.path.
    saved = sys.path[:]
    sys.path = [_TS_DIR] + [p for p in sys.path if p != _TS_DIR]
    try:
        spec = importlib.util.spec_from_file_location(
            "_ts_utils", os.path.join(_TS_DIR, "utils.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _central_coverage_test_fn = mod.central_coverage_test
    finally:
        sys.path = saved
    return _central_coverage_test_fn


def _flatten_nested_mixture(mix):
    """Flatten MixtureSameFamily(cat_outer, MixtureSameFamily(cat_inner, MVN)) → MixtureSameFamily(cat_flat, MVN).

    SimpleCVAE.inference returns a two-level mixture (outer = uniform over prior samples,
    inner = per-sample decoder GMM). central_coverage_test expects a flat mixture with MVN
    components so it can access .loc and .covariance() directly.
    """
    import distrax
    from distributions import JointGaussianMixture
    if isinstance(mix, JointGaussianMixture):
        return mix._base  # already flat MixtureSameFamily(Categorical, MVNFullCov); time dim untransformed
    inner = mix.components_distribution
    if not isinstance(inner, distrax.MixtureSameFamily):
        return mix  # already flat
    outer_probs = mix.mixture_distribution.probs    # (b, s)
    inner_probs = inner.mixture_distribution.probs  # (b, s, K)
    flat_probs = (outer_probs[..., None] * inner_probs)  # (b, s, K)
    b = flat_probs.shape[0]
    flat_probs = flat_probs.reshape(b, -1)           # (b, s*K)
    mvn = inner.components_distribution
    loc = mvn.loc                                    # (b, s, K, D)
    D = loc.shape[-1]
    flat_loc = loc.reshape(b, -1, D)                 # (b, s*K, D)
    flat_cov = mvn.covariance().reshape(b, -1, D, D) # (b, s*K, D, D)
    return distrax.MixtureSameFamily(
        distrax.Categorical(probs=flat_probs),
        distrax.MultivariateNormalFullCovariance(loc=flat_loc, covariance_matrix=flat_cov),
    )


def compute_basic_metrics(dm: jnp.ndarray, x: jnp.ndarray) -> dict:
    """Lightweight dataset-level statistics, excluding the time column."""
    dm_vals = dm[..., :-1]
    x_vals = x[..., :-1]
    return {
        "dm_mean": float(jnp.nanmean(dm_vals)),
        "dm_var": float(jnp.nanvar(dm_vals)),
        "x_mean": float(jnp.nanmean(x_vals)),
        "x_var": float(jnp.nanvar(x_vals)),
    }


def compute_es_scale(dm: jnp.ndarray, x: jnp.ndarray) -> np.ndarray:
    """Per-dimension scale (D,) for standardizing the joint Energy/Variogram.

    Each dimension is divided by its own spread so no dimension dominates the
    L2 / pairwise distances:
      - variable columns [:M]: std over `dm`.
      - time column [M]: std of the *horizon* (x time - last observed dm time),
        NOT the std of absolute time. Horizon is the coordinate the metrics are
        scored in (it aligns rows for pooling and removes the arbitrary
        interventional-time offset), so its own spread is the right scale.

    Use this single scale everywhere (global and horizon-binned metrics) so the
    time standardization is identical across the whole evaluation.
    """
    dm_np = np.asarray(dm)
    x_np = np.asarray(x)
    D = dm_np.shape[-1]
    M = D - 1
    var_scale = np.std(dm_np[..., :M].reshape(-1, M), axis=0)      # (M,)
    last_dm = dm_np[:, :, -1].max(axis=1)                          # (N,)
    horizon = x_np[:, :, -1] - last_dm[:, None]                    # (N, T)
    t_scale = np.std(horizon)
    return np.concatenate([var_scale, [t_scale]]).astype(np.float32)


def compute_nll_from_dist(decoded_dist, x: jnp.ndarray) -> float:
    """Mean negative log-likelihood under a distribution with batch_shape=(N,),
    event_shape=(D,). `x` is (N, T, D); we score every time step independently."""
    return float(-jnp.mean(decoded_dist.log_prob(x.swapaxes(0, 1))))


def compute_central_coverage_from_dist(
    decoded_dist,
    x: jnp.ndarray,
    time_values: Sequence[float],
    quantiles: jnp.ndarray,
    rng: jnp.ndarray,
    n_samples: int = 1000,
    *,
    atol: float = 1e-6,
) -> jnp.ndarray:
    """HPD-region outlier fraction at selected time values. Returns shape (Q, len(time_values)).

    For each requested time value t the predicted distribution is conditioned on
    time=t analytically (Schur-complement conditioning of the GMM components).
    HPD thresholds are estimated by sampling from the resulting conditional
    M-dimensional distribution; observations are scored against those thresholds.

    Returns fraction of observations *outside* the HPD region (outlier fraction,
    0–1 scale). A calibrated model at quantile q should give 1-q.
    """
    if x.ndim != 3:
        raise ValueError("x must be (N, T, D) for central coverage evaluation")
    N, _, D = x.shape
    M = D - 1
    time_points_full = jnp.array(x[0, :, -1])  # (T,)

    requested = jnp.asarray(list(time_values), dtype=time_points_full.dtype)
    groups = []
    for v in requested:
        idx = jnp.where(jnp.abs(time_points_full - v) <= atol)[0]
        if idx.size == 0:
            tmin = float(jnp.min(time_points_full))
            tmax = float(jnp.max(time_points_full))
            raise ValueError(
                f"No samples with time={float(v)} found in x "
                f"(available range [{tmin}, {tmax}]). Note that interventional "
                f"time labels are offset by n_obs_samples — pass values in that range."
            )
        groups.append(idx)

    try:
        evt_dim = int(decoded_dist.event_shape[0])
    except Exception:
        evt_dim = None
    if evt_dim is None or evt_dim != (M + 1):
        raise ValueError(f"decoded distribution event dim={evt_dim} != expected {M+1}")

    results = []  # list of (Q,) per time value → assembled to (T_q, Q)
    for v_idx, v in enumerate(requested):
        rng, t_rng = jax.random.split(rng)
        t_float = float(v)

        # Build p(X | time=t) — dispatches between bucketed and legacy GMM paths.
        cond_dist = _conditional_data_dist_on_time(decoded_dist, t_float, M)

        # --- Score observations at this time value (k replicates) ---
        idx    = groups[v_idx]
        x_at_t = x[:, idx, :M]  # (N, k, M)
        # vmap over replicate axis (axis 1): each call (N, M) → (N,)
        lp_obs = jax.vmap(
            cond_dist.log_prob, in_axes=1
        )(x_at_t).T  # (N, k)

        # --- HPD thresholds from model samples ---
        samples  = cond_dist.sample(seed=t_rng, sample_shape=(n_samples,))  # (S, N, M)
        lp_samp  = jax.vmap(cond_dist.log_prob)(samples).T                   # (N, S)

        t_outlier = []
        for q in quantiles:
            threshold = jnp.percentile(
                lp_samp, (1.0 - float(q)) * 100.0, axis=1)   # (N,)
            inside = lp_obs >= threshold[:, None]             # (N, k)
            t_outlier.append(float(1.0 - jnp.mean(inside)))  # outlier fraction
        results.append(t_outlier)  # (T_q, Q)

    return jnp.array(results).T  # (Q, T_q)


def compute_joint_coverage_from_dist(
    decoded_dist,
    x: jnp.ndarray,
    quantiles: jnp.ndarray,
    rng: jnp.ndarray,
    n_samples: int = 1000,
) -> jnp.ndarray:
    """Joint HPD-region calibration without time conditioning.

    For each quantile q, estimates the HPD threshold from model samples (log_prob
    under the predicted joint) and checks what fraction of real observations fall
    inside. Returns shape (Q,). If well-calibrated, values ≈ quantiles.
    """
    if x.ndim != 3:
        raise ValueError("x must be (N, T, D)")

    # Score observations: vmap over time so each call is (N, D) → (N,)
    lp_obs = jax.vmap(
        lambda x_t: decoded_dist.log_prob(x_t), in_axes=1, out_axes=1
    )(x)  # (N, T)

    # Score GMM samples (cheap: no neural-network forward pass)
    samples = decoded_dist.sample(seed=rng, sample_shape=(n_samples,))  # (S, N, D)
    lp_samp = jax.vmap(decoded_dist.log_prob)(samples).T                 # (N, S)

    results = []
    for q in quantiles:
        threshold = jnp.percentile(lp_samp, (1.0 - float(q)) * 100.0, axis=1)  # (N,)
        inside = lp_obs >= threshold[:, None]                                    # (N, T)
        results.append(float(jnp.mean(inside)))
    return jnp.array(results)                                                    # (Q,)


def compute_crps_from_samples(samples: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    """Per-variable joint CRPS, sample-based estimator (Gneiting & Raftery 2007).

    CRPS(F, y) = E|X - y| - 0.5 * E|X - X'|, with X, X' iid ~ F.

    `samples`: (S, B, D) draws from the joint predictive distribution.
    `x`:       (B, T, D) observations (T replicates per batch element).

    Unbiased (fair) estimator: the self-distance term averages over ordered
    pairs s≠s' (÷ S(S-1), not ÷ S²), so the expected score does not depend
    on the ensemble size S — required for comparing methods/oracles run
    with different sample counts.

    Returns shape (D,) — CRPS averaged over batch and time, per dimension.
    The last entry corresponds to the time dimension (sanity check on the
    time marginal). Lower is better; CRPS is a proper score.
    """
    s = samples                                                  # (S, B, D)
    y = x                                                         # (B, T, D)
    S = s.shape[0]
    term1 = jnp.mean(jnp.abs(s[:, :, None, :] - y[None, :, :, :]),
                     axis=0)                                     # (B, T, D)
    term2 = 0.5 * jnp.sum(jnp.abs(s[:, None, :, :] - s[None, :, :, :]),
                          axis=(0, 1)) / (S * (S - 1))           # (B, D)
    crps = jnp.mean(term1, axis=1) - term2                       # (B, D)
    return jnp.mean(crps, axis=0)                                # (D,)


def compute_energy_score_from_samples(
    samples: jnp.ndarray,
    x: jnp.ndarray,
    scale: jnp.ndarray = None,
    time_origin: jnp.ndarray = None,
) -> float:
    """Multivariate joint Energy Score (β=1), sample-based.

    ES(F, y) = E||X - y|| - 0.5 * E||X - X'||, with X, X' iid ~ F and ||·||=L2.

    `samples`: (S, B, D); `x`: (B, T, D). Scored over the *full* joint
    (variables + time) — consistent with the model's "time is just another
    dimension" framing.

    `scale`: optional (D,) per-dimension scale (e.g. from `compute_es_scale`).
    If provided, both samples and observations are divided by `scale` before
    scoring so the L2 distance is not dominated by any single dimension
    (in particular the time dimension, which lives on a much larger scale
    than the CIR variables). Strongly recommended.

    `time_origin`: optional (B,) per-row origin subtracted from the last (time)
    column of both samples and x, so time is scored in *horizon* coordinates
    (time - last observed time) — the same coordinate the binned metric uses.
    Energy Score is shift-invariant (distances cancel the per-row shift), so
    this is a no-op here; it is accepted for a uniform call signature.

    Lower is better. Unlike per-variable CRPS, this rewards correctly modelled
    cross-variable (and cross-variable–time) dependence.
    """
    s = jnp.asarray(samples)                                      # (S, B, D)
    y = jnp.asarray(x)                                            # (B, T, D)
    if time_origin is not None:
        to = jnp.asarray(time_origin)
        s = s.at[..., -1].add(-to[None, :])
        y = y.at[..., -1].add(-to[:, None])
    if scale is not None:
        scale = jnp.asarray(scale, dtype=jnp.float32)
        scale = jnp.where(scale < 1e-8, 1.0, scale)
        s = s / scale
        y = y / scale
    S = s.shape[0]
    norm1 = jnp.linalg.norm(s[:, :, None, :] - y[None, :, :, :],
                            axis=-1)                              # (S, B, T)
    term1 = jnp.mean(norm1, axis=0)                               # (B, T)
    norm2 = jnp.linalg.norm(s[:, None, :, :] - s[None, :, :, :],
                            axis=-1)                              # (S, S, B)
    # Unbiased: average self-distances over ordered pairs s != s'.
    term2 = 0.5 * jnp.sum(norm2, axis=(0, 1)) / (S * (S - 1))     # (B,)
    es = jnp.mean(term1, axis=1) - term2                          # (B,)
    return float(jnp.mean(es))


def compute_variogram_score_from_samples(
    samples: jnp.ndarray,
    x: jnp.ndarray,
    scale: jnp.ndarray = None,
    p: float = 0.5,
    time_origin: jnp.ndarray = None,
) -> float:
    """Variogram Score (order p), sample-based.

    VS_p(F, y) = sum_{i<j} (|y_i - y_j|^p - E_F[|X_i - X_j|^p])^2

    `samples`: (S, B, D); `x`: (B, T, D). Averaged over T true points and B.
    `scale`: optional (D,) per-dimension scale; strongly recommended so the
    time dimension does not dominate pairwise differences.

    `time_origin`: optional (B,) per-row origin subtracted from the last (time)
    column of both samples and x, so the variable–time cross terms are formed
    in *horizon* coordinates (time - last observed time). Unlike the Energy
    Score, the Variogram's cross-dimension terms are NOT shift-invariant, so
    this materially changes the result — use it so absolute time offsets (which
    are arbitrary) do not leak into the score.

    Lower is better. Sensitive to cross-dimension dependence structure in a way
    that Energy Score is not.
    """
    s = jnp.asarray(samples)                                         # (S, B, D)
    y = jnp.asarray(x)                                               # (B, T, D)
    if time_origin is not None:
        to = jnp.asarray(time_origin)
        s = s.at[..., -1].add(-to[None, :])
        y = y.at[..., -1].add(-to[:, None])
    if scale is not None:
        scale = jnp.asarray(scale, dtype=jnp.float32)
        scale = jnp.where(scale < 1e-8, 1.0, scale)
    else:
        scale = jnp.ones(s.shape[-1], dtype=jnp.float32)
    s_e = s / scale                                                  # (S, B, D)
    y_e = y / scale                                                  # (B, T, D)
    S = s_e.shape[0]
    d_s = jnp.abs(s_e[:, :, :, None] - s_e[:, :, None, :]) ** p     # (S, B, D, D)
    exp_diff = jnp.mean(d_s, axis=0)                                 # (B, D, D)
    # Debias: E[(y - d̄)²] = (y - E d)² + Var(d̄); subtract the unbiased
    # estimate of Var(d̄) = s²_d / S so the score does not depend on S.
    var_mean = jnp.sum((d_s - exp_diff[None]) ** 2, axis=0) / (S * (S - 1))
    y_diff = jnp.abs(y_e[:, :, :, None] - y_e[:, :, None, :]) ** p  # (B, T, D, D)
    sq = (y_diff - exp_diff[:, None]) ** 2 - var_mean[:, None]       # (B, T, D, D)
    D = s.shape[-1]
    mask = jnp.triu(jnp.ones((D, D), dtype=jnp.bool_), k=1)
    vs = jnp.sum(sq * mask[None, None], axis=(-2, -1))               # (B, T)
    vs = jnp.mean(vs, axis=1)                                        # (B,)
    return float(jnp.mean(vs))


def _is_bucketed_components(decoded_dist):
    """True if decoded_dist.components_distribution is a BucketedJointGaussianUniform."""
    try:
        import sys, importlib.util, os
        if "distributions" not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                "distributions",
                os.path.join(_TS_DIR, "distributions.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules["distributions"] = mod
        from distributions import BucketedJointGaussianUniform
        return isinstance(decoded_dist.components_distribution,
                          BucketedJointGaussianUniform)
    except Exception:
        return False


def _is_joint_gmm(decoded_dist):
    """True if decoded_dist is a JointGaussianMixture (transform-aware GMM joint)."""
    try:
        import sys, importlib.util, os
        if "distributions" not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                "distributions", os.path.join(_TS_DIR, "distributions.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules["distributions"] = mod
        from distributions import JointGaussianMixture
        return isinstance(decoded_dist, JointGaussianMixture)
    except Exception:
        return False


def _conditional_data_dist_on_time(decoded_dist, t_float: float, M: int):
    """Build p(X | time=t) as a distrax distribution with batch_shape=(N,)
    and event_shape=(M,). Dispatches on the inner component type:
        - BucketedJointGaussianUniform → uniform outer mixture of per-z MVN-TriL
        - JointGaussianMixture → its own (transform-aware) Schur conditional
        - else (legacy GMM) → Schur-complement of the joint Gaussian mixture
    """
    if _is_joint_gmm(decoded_dist):
        return decoded_dist.conditional_data_given_time(jnp.asarray(t_float))
    if _is_bucketed_components(decoded_dist):
        import distrax
        inner = decoded_dist.components_distribution
        # inner batch_shape: (N, S); event (M+1); conditional MVN over M dims.
        mvn_S = inner.conditional_data_given_time(jnp.asarray(t_float))
        outer_probs = decoded_dist.mixture_distribution.probs  # (N, S)
        return distrax.MixtureSameFamily(
            distrax.Categorical(probs=outer_probs),
            mvn_S,
        )
    return _condition_gmm_on_time(decoded_dist, t_float, M)


def _condition_gmm_on_time(decoded_dist, t_float: float, M: int):
    """Analytically condition a (flat) GMM with event_shape=(M+1,) on time=t_float.

    Returns a distrax MixtureSameFamily over the M variable dimensions,
    using the same Schur-complement formulas as `compute_central_coverage_from_dist`.
    """
    import distrax
    flat_dist = _flatten_nested_mixture(decoded_dist)
    w   = flat_dist.mixture_distribution.probs             # (N, K)
    mu  = flat_dist.components_distribution.loc            # (N, K, M+1)
    cov = flat_dist.components_distribution.covariance()   # (N, K, M+1, M+1)

    mu_A   = mu[..., :M]
    mu_B   = mu[..., M]
    cov_AA = cov[..., :M, :M]
    cov_AB = cov[..., :M, M]
    cov_BB = cov[..., M, M]

    log_p_t = jax.scipy.stats.norm.logpdf(
        t_float, loc=mu_B, scale=jnp.sqrt(jnp.clip(cov_BB, 1e-12)))
    log_w_cond = jnp.log(jnp.clip(w, 1e-40)) + log_p_t
    log_w_cond -= jax.nn.logsumexp(log_w_cond, axis=-1, keepdims=True)
    w_cond = jnp.exp(log_w_cond)

    delta  = (t_float - mu_B) / jnp.clip(cov_BB, 1e-12)
    mu_cond = mu_A + cov_AB * delta[..., None]
    outer  = (cov_AB[..., :, None] * cov_AB[..., None, :] /
              jnp.clip(cov_BB[..., None, None], 1e-12))
    eye_j  = 1e-5 * jnp.eye(M)[None, None, :, :]
    cov_cond = cov_AA - outer + eye_j

    return distrax.MixtureSameFamily(
        distrax.Categorical(probs=w_cond),
        distrax.MultivariateNormalFullCovariance(
            loc=mu_cond, covariance_matrix=cov_cond),
    )


def _resolve_time_indices(x: jnp.ndarray, time_values: Sequence[float], atol: float):
    """Helper: locate the time-axis indices in x corresponding to each requested t.

    Returns (requested, groups) where `groups` is a list of jnp.ndarray of
    matching time-axis indices.
    """
    time_points_full = jnp.array(x[0, :, -1])
    requested = jnp.asarray(list(time_values), dtype=time_points_full.dtype)
    groups = []
    for v in requested:
        idx = jnp.where(jnp.abs(time_points_full - v) <= atol)[0]
        if idx.size == 0:
            tmin = float(jnp.min(time_points_full))
            tmax = float(jnp.max(time_points_full))
            raise ValueError(
                f"No samples with time={float(v)} found in x "
                f"(available range [{tmin}, {tmax}]).")
        groups.append(idx)
    return requested, groups


def compute_conditional_crps_from_dist(
    decoded_dist,
    x: jnp.ndarray,
    time_values: Sequence[float],
    rng: jnp.ndarray,
    n_samples: int = 200,
    *,
    atol: float = 1e-6,
) -> jnp.ndarray:
    """Per-variable CRPS of the time-conditional predictive distribution.

    For each t in `time_values`, analytically conditions the GMM on time=t
    (Schur complement), draws `n_samples` from the resulting M-dim conditional,
    and computes per-variable CRPS against observations recorded at time t.

    Returns shape (T_q, M) — CRPS per requested time value, per variable.
    """
    if x.ndim != 3:
        raise ValueError("x must be (N, T, D)")
    D = x.shape[-1]
    M = D - 1
    requested, groups = _resolve_time_indices(x, time_values, atol)

    results = []
    for v_idx, v in enumerate(requested):
        rng, t_rng = jax.random.split(rng)
        cond = _conditional_data_dist_on_time(decoded_dist, float(v), M)
        samples = cond.sample(seed=t_rng, sample_shape=(n_samples,))  # (S, N, M)
        y = x[:, groups[v_idx], :M]                                   # (N, k, M)
        term1 = jnp.mean(jnp.abs(samples[:, :, None, :] - y[None, :, :, :]),
                         axis=0)                                       # (N, k, M)
        # Unbiased: ordered pairs s != s'.
        term2 = 0.5 * jnp.sum(
            jnp.abs(samples[:, None, :, :] - samples[None, :, :, :]),
            axis=(0, 1)) / (n_samples * (n_samples - 1))               # (N, M)
        crps = jnp.mean(term1, axis=1) - term2                         # (N, M)
        results.append(jnp.mean(crps, axis=0))                         # (M,)
    return jnp.stack(results, axis=0)                                  # (T_q, M)


def compute_conditional_energy_from_dist(
    decoded_dist,
    x: jnp.ndarray,
    time_values: Sequence[float],
    rng: jnp.ndarray,
    n_samples: int = 200,
    *,
    scale: jnp.ndarray = None,
    atol: float = 1e-6,
) -> jnp.ndarray:
    """Multivariate Energy Score of the time-conditional predictive distribution.

    For each t in `time_values`, conditions on time=t and computes the
    sample-based Energy Score on the M-dim conditional vs. observations at t.

    `scale`: optional (M,) per-variable scale (e.g. per-column std of `dm`'s
    variable columns). Applied before computing L2 distances. Recommended
    only if variables themselves live on very different scales — for CIR-style
    data with comparable scales it has little effect.

    Returns shape (T_q,).
    """
    if x.ndim != 3:
        raise ValueError("x must be (N, T, D)")
    D = x.shape[-1]
    M = D - 1
    requested, groups = _resolve_time_indices(x, time_values, atol)

    if scale is not None:
        scale = jnp.asarray(scale[:M], dtype=jnp.float32)
        scale = jnp.where(scale < 1e-8, 1.0, scale)

    results = []
    for v_idx, v in enumerate(requested):
        rng, t_rng = jax.random.split(rng)
        cond = _conditional_data_dist_on_time(decoded_dist, float(v), M)
        samples = cond.sample(seed=t_rng, sample_shape=(n_samples,))  # (S, N, M)
        y = x[:, groups[v_idx], :M]                                   # (N, k, M)
        if scale is not None:
            samples = samples / scale
            y = y / scale
        norm1 = jnp.linalg.norm(samples[:, :, None, :] - y[None, :, :, :],
                                axis=-1)                              # (S, N, k)
        term1 = jnp.mean(norm1, axis=0)                               # (N, k)
        norm2 = jnp.linalg.norm(samples[:, None, :, :] - samples[None, :, :, :],
                                axis=-1)                              # (S, S, N)
        # Unbiased: ordered pairs s != s'.
        term2 = 0.5 * jnp.sum(norm2, axis=(0, 1)) / \
            (n_samples * (n_samples - 1))                             # (N,)
        es = jnp.mean(term1, axis=1) - term2                          # (N,)
        results.append(float(jnp.mean(es)))
    return jnp.array(results)                                         # (T_q,)


def compute_ate_from_samples(
    samples: jnp.ndarray,
    dm: jnp.ndarray,
    x: jnp.ndarray,
    intervention_vectors: jnp.ndarray,
) -> dict:
    """Sample-based analogue of utils.compute_ate_evaluation.

    samples has shape (..., batch, D) with arbitrary leading sampling axes
    (e.g. (S, batch, D) from `decoded_dist.sample(sample_shape=(S,))`). The
    leading axes are averaged to estimate E[X | dm, intervention] per variable.
    Returns the same dict schema as utils.compute_ate_evaluation.
    """
    samples_f = samples.astype(jnp.float32)
    # Average over all leading axes except the last two (batch, D).
    leading = tuple(range(samples_f.ndim - 2))
    pred_mean_full = jnp.mean(samples_f, axis=leading)        # (batch, D)
    pred_mean_vars = pred_mean_full[:, :-1]                   # (batch, D-1)

    dm_mean = jnp.mean(dm[:, :, :-1].astype(jnp.float32), axis=1)
    x_mean = jnp.mean(x[:, :, :-1].astype(jnp.float32), axis=1)

    ate_true = x_mean - dm_mean
    ate_pred = pred_mean_vars - dm_mean

    ate_true_mean = jnp.mean(ate_true, axis=0)
    ate_pred_mean = jnp.mean(ate_pred, axis=0)
    ate_bias_per_var = ate_pred_mean - ate_true_mean
    # MAE over per-(row, variable) errors — batch-averaging the signed errors
    # first would let them cancel and degenerate the metric into a bias.
    ate_mae = float(jnp.mean(jnp.abs(ate_pred - ate_true)))
    # |batch-mean signed error| per variable, averaged — the old "ate_mae".
    ate_bias = float(jnp.mean(jnp.abs(ate_bias_per_var)))
    ate_rmse = float(jnp.sqrt(jnp.mean(jnp.mean((ate_pred - ate_true) ** 2, axis=0))))

    n_vars = dm.shape[-1] - 1
    interv_target = jnp.argmax(jnp.abs(intervention_vectors[:, :-1]), axis=-1)

    per_intervention_target = {}
    for t in range(n_vars):
        mask = interv_target == t
        n_t = int(jnp.sum(mask))
        if n_t > 0:
            per_intervention_target[t] = {
                "ate_true": jnp.mean(ate_true[mask], axis=0),
                "ate_pred": jnp.mean(ate_pred[mask], axis=0),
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


def ate_dict_to_json(ate: dict) -> dict:
    """Convert an ATE dict (with jnp arrays + int keys) to JSON-serializable form."""
    out = {
        "ate_true_mean": np.asarray(ate["ate_true_mean"]).tolist(),
        "ate_pred_mean": np.asarray(ate["ate_pred_mean"]).tolist(),
        "ate_bias_per_var": np.asarray(ate["ate_bias_per_var"]).tolist(),
        "ate_mae": float(ate["ate_mae"]),
        "ate_bias": float(ate["ate_bias"]) if "ate_bias" in ate else None,
        "ate_rmse": float(ate["ate_rmse"]),
        "per_intervention_target": {
            str(k): {
                "ate_true": np.asarray(v["ate_true"]).tolist(),
                "ate_pred": np.asarray(v["ate_pred"]).tolist(),
                "n": int(v["n"]),
            }
            for k, v in ate["per_intervention_target"].items()
        },
    }
    return out


def parse_csv_ints(s: str) -> list:
    return [int(x) for x in s.split(",") if x.strip()]


def parse_csv_floats(s: str) -> list:
    return [float(x) for x in s.split(",") if x.strip()]


def parse_horizon_bins(s: str) -> list:
    """Parse a comma-separated list of bin edges into [(lo, hi), ...] tuples.

    Example: "0,10,30,80" → [(0, 10), (10, 30), (30, 80)]
    The number of bins is len(edges) - 1. A sample with horizon h is assigned
    to bin b iff edges[b] <= h < edges[b+1] (right-open, last bin right-closed).
    """
    edges = [float(x) for x in s.split(",") if x.strip()]
    if len(edges) < 2:
        raise ValueError("horizon-bins needs at least 2 edges (1 bin)")
    return list(zip(edges[:-1], edges[1:]))


def _horizon_bin_assignment(dm: jnp.ndarray, x: jnp.ndarray,
                            horizon_bins) -> tuple:
    """Compute per-(n,k) horizon-bin index and a per-instance last_dm time.

    Returns (bin_idx, last_dm_t) where
      bin_idx:    (N, T) int, -1 if outside all bins.
      last_dm_t:  (N,) float.
    """
    last_dm_t = np.asarray(dm[:, :, -1]).max(axis=1)              # (N,)
    times_x   = np.asarray(x[:, :, -1])                            # (N, T)
    horizons  = times_x - last_dm_t[:, None]                       # (N, T)
    bin_idx = np.full(horizons.shape, -1, dtype=np.int32)
    for b, (lo, hi) in enumerate(horizon_bins):
        # right-open everywhere; include hi only on the last bin.
        if b == len(horizon_bins) - 1:
            sel = (horizons >= lo) & (horizons <= hi)
        else:
            sel = (horizons >= lo) & (horizons < hi)
        bin_idx[sel] = b
    return bin_idx, last_dm_t


@jax.jit
def _crps_per_var_sort(samples: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Per-variable CRPS via the sort trick — UNBIASED (fair) estimator:
    term1 - 0.5 * sum_{i≠j} |s_i - s_j| / (S(S-1)), so the expected score is
    independent of ensemble size S. O(S log S · P · M).

    samples: (S, P, M), y: (P, M) -> (P, M).
    """
    S = samples.shape[0]
    term1 = jnp.mean(jnp.abs(samples - y[None, :, :]), axis=0)             # (P, M)
    s_sorted = jnp.sort(samples, axis=0)                                    # (S, P, M)
    i = jnp.arange(1, S + 1, dtype=samples.dtype)
    weights = (2.0 * i - (S + 1)) / (S * (S - 1))                           # (S,)
    term2 = jnp.sum(weights[:, None, None] * s_sorted, axis=0)              # (P, M)
    return term1 - term2


@functools.partial(jax.jit, static_argnames=("p",))
def _variogram_score_jax(samples: jnp.ndarray, y: jnp.ndarray,
                         scale: jnp.ndarray, p: float = 0.5) -> jnp.ndarray:
    """Variogram Score (order p), sample-based. GPU path.

    VS_p(F, y) = sum_{i<j} (|y_i - y_j|^p - E_F[|X_i - X_j|^p])^2

    samples: (S, P, M), y: (P, M), scale: (M,). Returns (P,).
    Lower is better. Sensitive to cross-dimension dependence structure.
    """
    s_e = samples / scale                                            # (S, P, M)
    y_e = y / scale                                                  # (P, M)
    S = s_e.shape[0]
    d_s = jnp.abs(s_e[:, :, :, None] - s_e[:, :, None, :]) ** p     # (S, P, M, M)
    exp_diff = jnp.mean(d_s, axis=0)                                 # (P, M, M)
    # Debias the plug-in square: subtract Var(d̄) estimate so the expected
    # score is independent of ensemble size S.
    var_mean = jnp.sum((d_s - exp_diff[None]) ** 2, axis=0) / (S * (S - 1))
    y_diff = jnp.abs(y_e[:, :, None] - y_e[:, None, :]) ** p        # (P, M, M)
    sq = (y_diff - exp_diff) ** 2 - var_mean                         # (P, M, M)
    M = samples.shape[-1]
    mask = jnp.triu(jnp.ones((M, M), dtype=jnp.bool_), k=1)
    return jnp.sum(sq * mask[None], axis=(-2, -1))                   # (P,)


@jax.jit
def _energy_score_jax(samples: jnp.ndarray, y: jnp.ndarray,
                      scale: jnp.ndarray) -> jnp.ndarray:
    """Sample-based Energy Score (β=1), unbiased (fair) estimator. GPU path.

    samples: (S, P, M), y: (P, M), scale: (M,) or None-substitute (broadcasts
    via scale=1). Returns (P,).
    """
    s_e = samples / scale
    y_e = y / scale
    S = s_e.shape[0]
    norm1 = jnp.linalg.norm(s_e - y_e[None, :, :], axis=-1)                 # (S, P)
    term1 = jnp.mean(norm1, axis=0)                                          # (P,)
    diff = s_e[:, None, :, :] - s_e[None, :, :, :]                          # (S, S, P, M)
    norm2 = jnp.linalg.norm(diff, axis=-1)                                  # (S, S, P)
    # Unbiased: average self-distances over ordered pairs s != s'.
    term2 = 0.5 * jnp.sum(norm2, axis=(0, 1)) / (S * (S - 1))               # (P,)
    return term1 - term2


def compute_horizon_binned_metrics_from_samples(
    samples,
    dm,
    x,
    horizon_bins,
    *,
    es_scale=None,
    seed: int = 0,
) -> dict:
    """Per-instance horizon-binned proper scoring rules (fully vectorised over N).

    Mirrors the global joint metrics exactly, but restricted to samples/GT that
    fall within each horizon bin. For each batch element n and bin b, model
    samples from n whose horizon falls in b are scored against GT observations
    from n whose horizon falls in b — same conditioning context, same as the
    joint formulation. Per-instance scores are then averaged over batch elements
    that have at least one model sample and one GT observation in the bin.

      * Energy Score ES(F, y) = E||X - y|| - 0.5 E||X - X'||, averaged over
        GT observations in the bin; over the joint (vars + horizon) vector.
      * Variogram Score VS(F, y) = sum_{i<j} (|y_i-y_j|^p - E[|X_i-X_j|^p])^2
        with p=0.5, averaged over GT observations in the bin; over joint dims.
      * Per-variable CRPS — variable-only (horizon excluded), unscaled.

    All three metrics are computed with a single pass of vectorised numpy ops
    over the N dimension (no Python loop over batch elements).

    Args:
        samples: (S, N, D)  joint samples from the model. Last dim is time.
        dm:      (N, T_obs, D)
        x:       (N, T_x,   D) ground-truth interventional samples.
        horizon_bins: list of (lo, hi) tuples (right-open except last).
        es_scale: (D,) per-dimension scale. Applied to Energy/Variogram;
            CRPS uses natural units and ignores it.

    Returns dict with:
        cond_energy:    (B_bins,)   Energy Score averaged over batch elements
        cond_variogram: (B_bins,)   Variogram Score averaged over batch elements
        cond_crps:      (B_bins, M) per-variable CRPS averaged over batch elements
        bin_counts:     (B_bins,)   total GT observations per bin (all batch elems)
        bin_edges:      list of (lo, hi)
    """
    samples_np = np.asarray(samples, dtype=np.float64)
    dm_np      = np.asarray(dm)
    x_np       = np.asarray(x,       dtype=np.float64)
    S, N, D = samples_np.shape
    M = D - 1
    B_bins = len(horizon_bins)

    last_dm  = dm_np[:, :, -1].max(axis=1)                                # (N,)
    sample_h = samples_np[..., -1] - last_dm[None, :]                     # (S, N)
    sample_X = samples_np[..., :M]                                         # (S, N, M)
    gt_h     = x_np[..., -1] - last_dm[:, None]                           # (N, T_x)
    gt_X     = x_np[..., :M]                                               # (N, T_x, M)

    if es_scale is not None:
        scale = np.asarray(es_scale)[:D].astype(np.float64)
        scale = np.where(scale < 1e-8, 1.0, scale)
    else:
        scale = np.ones(D, dtype=np.float64)

    # Scaled joint (vars + horizon) — used for ES and VS.
    sm_XT = np.concatenate([sample_X / scale[:M],
                             sample_h[:, :, None] / scale[M:]], axis=-1)  # (S, N, D)
    gt_XT = np.concatenate([gt_X / scale[:M],
                             gt_h[:, :, None] / scale[M:]], axis=-1)       # (N, T_x, D)

    p_order = 0.5
    triu_D  = np.triu(np.ones((D, D), dtype=bool), k=1)

    # Pre-compute all pairwise distances — independent of binning, reused per bin.
    # cross_XT: (S, N, T_x)  ||sm[s,n] - gt[n,k]|| (scaled joint)
    cross_XT = np.linalg.norm(
        sm_XT[:, :, None, :] - gt_XT[None, :, :, :], axis=-1)
    # self_XT:  (S, S, N)    ||sm[s,n] - sm[s',n]|| (scaled joint)
    self_XT = np.linalg.norm(
        sm_XT[:, None, :, :] - sm_XT[None, :, :, :], axis=-1)
    # sm_dim_diff: (S, N, D, D)  |sm[s,n,i] - sm[s,n,j]|^p (scaled, for VS)
    sm_dim_diff = np.abs(
        sm_XT[:, :, :, None] - sm_XT[:, :, None, :]) ** p_order
    # gt_dim_diff: (N, T_x, D, D)  |gt[n,k,i] - gt[n,k,j]|^p (scaled, for VS)
    gt_dim_diff = np.abs(
        gt_XT[:, :, :, None] - gt_XT[:, :, None, :]) ** p_order
    # cross_X: (S, N, T_x, M)  |sm[s,n,j] - gt[n,k,j]| (unscaled vars, for CRPS)
    cross_X = np.abs(sample_X[:, :, None, :] - gt_X[None, :, :, :])
    # self_X:  (S, S, N, M)   |sm[s,n,j] - sm[s',n,j]| (unscaled vars, for CRPS)
    self_X = np.abs(sample_X[:, None, :, :] - sample_X[None, :, :, :])

    bin_counts     = np.zeros(B_bins, dtype=np.int64)
    cond_energy    = np.full(B_bins,      np.nan, dtype=np.float64)
    cond_variogram = np.full(B_bins,      np.nan, dtype=np.float64)
    cond_crps      = np.full((B_bins, M), np.nan, dtype=np.float64)

    for b, (lo, hi) in enumerate(horizon_bins):
        last_bin = (b == B_bins - 1)
        if last_bin:
            sm_in = (sample_h >= lo) & (sample_h <= hi)   # (S, N) bool
            gt_in = (gt_h     >= lo) & (gt_h     <= hi)    # (N, T_x) bool
        else:
            sm_in = (sample_h >= lo) & (sample_h < hi)
            gt_in = (gt_h     >= lo) & (gt_h     < hi)

        sm_cnt = sm_in.sum(axis=0).astype(np.float64)   # (N,)
        gt_cnt = gt_in.sum(axis=1).astype(np.float64)   # (N,)
        bin_counts[b] = int(gt_cnt.sum())
        # The unbiased self-distance / variance terms need >= 2 model
        # samples in the bin.
        valid = (sm_cnt >= 2) & (gt_cnt > 0)
        if not valid.any():
            continue
        # Number of ordered sample pairs s != s' per row (>=1 to avoid /0;
        # rows with sm_cnt < 2 are excluded by `valid` anyway).
        n_pairs = np.maximum(sm_cnt * (sm_cnt - 1), 1)            # (N,)

        # ---- Energy Score (unbiased) ----
        # term1[n] = sum_{s in bin, k in bin} cross_XT[s,n,k] / (sm_cnt[n]*gt_cnt[n])
        mask_xy = sm_in[:, :, None] & gt_in[None, :, :]          # (S, N, T_x)
        t1 = np.where(mask_xy, cross_XT, 0.0).sum(axis=(0, 2)) \
             / np.maximum(sm_cnt * gt_cnt, 1)                     # (N,)
        # term2[n] = 0.5 * sum_{s != s' in bin} self_XT[s,s',n] / (cnt*(cnt-1))
        # (the diagonal s == s' contributes zeros to the masked sum).
        mask_xx = sm_in[:, None, :] & sm_in[None, :, :]          # (S, S, N)
        t2 = 0.5 * np.where(mask_xx, self_XT, 0.0).sum(axis=(0, 1)) \
             / n_pairs                                            # (N,)
        cond_energy[b] = float((t1 - t2)[valid].mean())

        # ---- Variogram Score (debiased plug-in) ----
        # exp_pair[n,i,j] = mean_s |sm[s,n,i]-sm[s,n,j]|^p  (masked to bin)
        sm_msk = sm_in[:, :, None, None]
        cnt_ = np.maximum(sm_cnt[:, None, None], 1)
        exp_pair = (sm_dim_diff * sm_msk).sum(axis=0) / cnt_      # (N, D, D)
        # Var(d̄) estimate = s²_d / cnt: subtract so E[score] is cnt-free.
        var_pair = ((sm_dim_diff - exp_pair[None]) ** 2 * sm_msk).sum(axis=0) \
                   / (cnt_ * np.maximum(cnt_ - 1, 1))             # (N, D, D)
        # vs_nk[n,k] = sum_{i<j} ((|gt..|^p - exp_pair)^2 - var_pair)
        sq = (gt_dim_diff - exp_pair[:, None, :, :]) ** 2 \
             - var_pair[:, None, :, :]                            # (N, T_x, D, D)
        vs_nk = np.sum(sq * triu_D[None, None], axis=(-2, -1))    # (N, T_x)
        vs_n = np.where(gt_in, vs_nk, 0.0).sum(axis=1) \
               / np.maximum(gt_cnt, 1)                            # (N,)
        cond_variogram[b] = float(vs_n[valid].mean())

        # ---- Per-variable CRPS (unscaled, vars only; unbiased) ----
        c1 = np.where(mask_xy[..., None], cross_X, 0.0).sum(axis=(0, 2)) \
             / np.maximum((sm_cnt * gt_cnt)[:, None], 1)          # (N, M)
        c2 = 0.5 * np.where(mask_xx[..., None], self_X, 0.0).sum(axis=(0, 1)) \
             / n_pairs[:, None]                                   # (N, M)
        cond_crps[b] = (c1 - c2)[valid].mean(axis=0)             # (M,)

    return {
        "cond_energy":    cond_energy,
        "cond_variogram": cond_variogram,
        "cond_crps":      cond_crps,
        "bin_counts":     bin_counts,
        "bin_edges":      list(horizon_bins),
    }


def compute_oracle_metrics_from_x(
    x,
    dm,
    horizon_bins=None,
    *,
    es_scale=None,
    seed: int = 0,
) -> dict:
    """Two-sample 'oracle' baseline: split x along time and score one half
    against the other using the same sample-based metrics we use on the model.

    Per batch row, time positions are randomly permuted and split 50/50: the
    first half acts as 'model samples' (shape (T/2, B, D), one time step per
    sample), the second half acts as the ground-truth observations
    (shape (B, T - T/2, D)). This gives the metric floor a perfectly-calibrated
    model could reach when both sides come from the same true distribution; the
    residual value is finite-sample noise.

    Args:
        x:        (B, T, D)         ground-truth interventional samples.
        dm:       (B, T_obs, D)     used for horizon computation in hbin.
        horizon_bins: optional list of (lo, hi); if None, skips hbin section.
        es_scale: (D,) per-dim scale for L2 normalization.

    Returns dict with floats / arrays:
        joint_energy_oracle, joint_variogram_oracle,
        hbin_cond_energy_oracle, hbin_cond_variogram_oracle,
        hbin_bin_counts_oracle.
    """
    rng = np.random.default_rng(seed)
    x_np = np.asarray(x)
    B, T, D = x_np.shape
    # Per-row permutation of time indices.
    perm = np.empty((B, T), dtype=np.int64)
    for n in range(B):
        perm[n] = rng.permutation(T)
    half = T // 2
    b_idx = np.arange(B)[:, None]
    samples_oracle = x_np[b_idx, perm[:, :half]]               # (B, half, D)
    samples_oracle = np.transpose(samples_oracle, (1, 0, 2))   # (half, B, D)
    gt_oracle      = x_np[b_idx, perm[:, half:]]               # (B, T-half, D)

    s_j  = jnp.asarray(samples_oracle)
    gt_j = jnp.asarray(gt_oracle)
    scale_j = jnp.asarray(es_scale) if es_scale is not None else None
    # Horizon coordinate for time: subtract each row's last observed dm time.
    last_dm_j = jnp.asarray(np.asarray(dm)[:, :, -1].max(axis=1)) \
        if dm is not None else None

    out = {
        "joint_energy_oracle":
            float(compute_energy_score_from_samples(
                s_j, gt_j, scale=scale_j, time_origin=last_dm_j)),
        "joint_variogram_oracle":
            float(compute_variogram_score_from_samples(
                s_j, gt_j, scale=scale_j, time_origin=last_dm_j)),
    }
    if horizon_bins is not None and dm is not None:
        # Pass the full (D,) scale incl. time — the binned Energy/Variogram are
        # now scored on the joint (vars + horizon).
        scale_full = None if es_scale is None else jnp.asarray(es_scale)
        hbin = compute_horizon_binned_metrics_from_samples(
            s_j, dm, gt_j, horizon_bins, es_scale=scale_full, seed=seed)
        out["hbin_cond_energy_oracle"]    = np.asarray(hbin["cond_energy"]).tolist()
        out["hbin_cond_variogram_oracle"] = np.asarray(hbin["cond_variogram"]).tolist()
        out["hbin_bin_counts_oracle"]     = np.asarray(hbin["bin_counts"]).tolist()
    return out


def compute_loo_oracle_metrics(x, dm, horizon_bins=None, *, es_scale=None) -> dict:
    """Leave-one-out oracle: every ground-truth point is scored against the
    empirical distribution of the REMAINING points of the same row — all
    samples compared against each other, no random split, no RNG.

    Uses the same unbiased estimators as the model-side scorers (self-distance
    terms over ordered pairs; Var(d̄) debiasing for the Variogram), so the
    expected scores are independent of ensemble size and directly comparable
    to model columns produced with any --ate-samples.

    NOTE: the ensemble comes from the same realized trajectory as the scored
    point, so this floor includes realization-level information no model
    conditioned on (dm, intervention) could have — report it as an
    unattainable lower bound, not as "perfect model" performance.

    Args:
        x:  (B, T, D) ground-truth interventional samples (last dim = time).
        dm: (B, T_obs, D) for the horizon origin (last observed time).
        horizon_bins: optional list of (lo, hi); right-open except last bin.
        es_scale: (D,) per-dim scale for Energy/Variogram (CRPS stays raw).

    Returns dict:
        joint_energy, joint_variogram: floats
        crps_per_var: (D,) — last entry is the horizon/time dimension
        hbin_cond_energy, hbin_cond_variogram: (B_bins,) (nan if < 3 pts)
        hbin_cond_crps: (B_bins, M)
        hbin_bin_counts: (B_bins,)
    """
    x_np  = np.asarray(x, dtype=np.float64)               # (B, T, D)
    dm_np = np.asarray(dm)
    B, T, D = x_np.shape
    M = D - 1
    if T < 3:
        raise ValueError("LOO oracle needs at least 3 points per row")

    last_dm  = dm_np[:, :, -1].max(axis=1)                # (B,)
    horizon  = x_np[:, :, -1] - last_dm[:, None]          # (B, T)

    if es_scale is not None:
        scale = np.asarray(es_scale, dtype=np.float64)[:D]
        scale = np.where(scale < 1e-8, 1.0, scale)
    else:
        scale = np.ones(D, dtype=np.float64)

    # Scaled joint coords (vars + horizon) for ES/VS; raw coords for CRPS
    # (per-dim, so the horizon offset cancels within a row anyway).
    z   = np.concatenate([x_np[..., :M] / scale[:M],
                          (horizon / scale[M])[..., None]], axis=-1)  # (B,T,D)
    raw = np.concatenate([x_np[..., :M], horizon[..., None]], axis=-1)

    p_order = 0.5
    triu_D = np.triu(np.ones((D, D), dtype=bool), k=1)

    # ---------- joint Energy Score ----------
    D2 = np.linalg.norm(z[:, :, None, :] - z[:, None, :, :], axis=-1)  # (B,T,T)
    r   = D2.sum(axis=2)                                  # (B, T) row sums
    tot = r.sum(axis=1)                                   # (B,)
    # held-out k: term1 = mean_{j≠k} d(k,j); term2 = unbiased mean pairwise
    # distance among the T-1 remaining points: sum_{j,l≠k} = tot - 2*r_k.
    t1 = r / (T - 1)
    t2 = 0.5 * (tot[:, None] - 2.0 * r) / ((T - 1) * (T - 2))
    joint_energy = float((t1 - t2).mean())

    # ---------- per-dim CRPS ----------
    A   = np.abs(raw[:, :, None, :] - raw[:, None, :, :])  # (B,T,T,D)
    rA   = A.sum(axis=2)                                   # (B,T,D)
    totA = rA.sum(axis=1)                                  # (B,D)
    c1 = rA / (T - 1)
    c2 = 0.5 * (totA[:, None] - 2.0 * rA) / ((T - 1) * (T - 2))
    crps_per_var = (c1 - c2).mean(axis=(0, 1))             # (D,)

    # ---------- joint Variogram Score ----------
    d_pt = np.abs(z[:, :, :, None] - z[:, :, None, :]) ** p_order  # (B,T,D,D)
    sum_d  = d_pt.sum(axis=1)                              # (B,D,D)
    sum_d2 = (d_pt ** 2).sum(axis=1)
    mean_k = (sum_d[:, None] - d_pt) / (T - 1)             # (B,T,D,D)
    # Unbiased Var over the T-1 remaining points, then /(T-1) = Var(d̄).
    var_k  = ((sum_d2[:, None] - d_pt ** 2)
              - (T - 1) * mean_k ** 2) / (T - 2)
    term   = (d_pt - mean_k) ** 2 - var_k / (T - 1)
    vs_k   = (term * triu_D[None, None]).sum(axis=(-2, -1))  # (B,T)
    joint_variogram = float(vs_k.mean())

    out = {
        "joint_energy":    joint_energy,
        "joint_variogram": joint_variogram,
        "crps_per_var":    crps_per_var,
    }
    if horizon_bins is None:
        return out

    # ---------- horizon-binned (LOO within each bin) ----------
    B_bins = len(horizon_bins)
    hb_energy    = np.full(B_bins,      np.nan)
    hb_variogram = np.full(B_bins,      np.nan)
    hb_crps      = np.full((B_bins, M), np.nan)
    hb_counts    = np.zeros(B_bins, dtype=np.int64)
    A_v = A[..., :M]                                       # raw vars only
    for b, (lo, hi) in enumerate(horizon_bins):
        if b == B_bins - 1:
            m = (horizon >= lo) & (horizon <= hi)          # (B,T)
        else:
            m = (horizon >= lo) & (horizon < hi)
        cnt = m.sum(axis=1).astype(np.float64)             # (B,)
        hb_counts[b] = int(cnt.sum())
        valid = cnt >= 3
        if not valid.any():
            continue
        den1 = np.maximum(cnt - 1, 1)
        den2 = np.maximum((cnt - 1) * (cnt - 2), 1)
        pair_m = m[:, :, None] & m[:, None, :]             # (B,T,T)

        # Energy
        r_b   = (D2 * pair_m).sum(axis=2)                  # (B,T) (rows ∉ bin: junk, masked)
        tot_b = (r_b * m).sum(axis=1)                      # (B,)
        t1 = r_b / den1[:, None]
        t2 = 0.5 * (tot_b[:, None] - 2.0 * r_b) / den2[:, None]
        es_row = ((t1 - t2) * m).sum(axis=1) / np.maximum(cnt, 1)
        hb_energy[b] = float(es_row[valid].mean())

        # CRPS (vars only)
        rA_b   = (A_v * pair_m[..., None]).sum(axis=2)     # (B,T,M)
        totA_b = (rA_b * m[..., None]).sum(axis=1)         # (B,M)
        c1 = rA_b / den1[:, None, None]
        c2 = 0.5 * (totA_b[:, None] - 2.0 * rA_b) / den2[:, None, None]
        crps_row = ((c1 - c2) * m[..., None]).sum(axis=1) \
                   / np.maximum(cnt, 1)[:, None]           # (B,M)
        hb_crps[b] = crps_row[valid].mean(axis=0)

        # Variogram
        m4 = m[:, :, None, None]
        sum_d_b  = (d_pt * m4).sum(axis=1)                 # (B,D,D)
        sum_d2_b = (d_pt ** 2 * m4).sum(axis=1)
        cnt4  = cnt[:, None, None, None]
        mean_kb = (sum_d_b[:, None] - d_pt) / np.maximum(cnt4 - 1, 1)
        var_kb  = ((sum_d2_b[:, None] - d_pt ** 2)
                   - (cnt4 - 1) * mean_kb ** 2) / np.maximum(cnt4 - 2, 1)
        term_b  = (d_pt - mean_kb) ** 2 - var_kb / np.maximum(cnt4 - 1, 1)
        vs_kb   = (term_b * triu_D[None, None]).sum(axis=(-2, -1))  # (B,T)
        vs_row  = (vs_kb * m).sum(axis=1) / np.maximum(cnt, 1)
        hb_variogram[b] = float(vs_row[valid].mean())

    out.update({
        "hbin_cond_energy":    hb_energy,
        "hbin_cond_variogram": hb_variogram,
        "hbin_cond_crps":      hb_crps,
        "hbin_bin_counts":     hb_counts,
    })
    return out


# ---------------------------------------------------------------------------
# Time-conditioned (exact-t) metrics
#
# The horizon-binned ("hbin") metrics above bin the model's JOINT samples by
# where their sampled time landed — they never charge a model for misallocating
# time mass, and a horizon-blind model is scored only on its self-selected
# samples. The "tcond" metrics below instead evaluate the model's analytic
# conditional p(X | t): for every unique observed time step t (the ground
# truth has multiple realizations per integer time step), the predicted joint
# over (X, t) is conditioned on t exactly (Schur complement / bucket routing),
# `n_samples` are drawn from the M-dim conditional, and the unbiased
# CRPS/Energy/Variogram estimators score them against ALL ground-truth points
# recorded at that t. Per-point scores are then aggregated into horizon bins
# (h = t - last_dm_time), weighted by the number of ground-truth points.
# ---------------------------------------------------------------------------

def _tcond_bin_of(h: float, bins) -> int:
    """Bin index of horizon h (right-open; last bin right-closed), or -1."""
    for b, (lo, hi) in enumerate(bins):
        if b == len(bins) - 1:
            if lo <= h <= hi:
                return b
        elif lo <= h < hi:
            return b
    return -1


def _tcond_prep_scale(es_scale, M):
    """First-M-entries per-variable scale (1.0 where degenerate or absent)."""
    if es_scale is None:
        return np.ones(M, dtype=np.float64)
    s = np.asarray(es_scale, dtype=np.float64)[:M].copy()
    s[s < 1e-8] = 1.0
    return s


def _tcond_point_scores(samples, y_pad, y_mask, scale):
    """Per-point CRPS / Energy / Variogram of an ensemble vs. grouped obs.

    samples: (S, R, M) — S conditional samples for each of R (row, t) groups.
    y_pad:   (R, kmax, M) ground-truth points at that t (NaN-padded).
    y_mask:  (R, kmax) bool — valid points.
    scale:   (M,) per-variable scale for ES/VS (CRPS is unscaled, matching the
             hbin conventions).

    Returns (crps_pt (R,kmax,M), es_pt (R,kmax), vs_pt (R,kmax)) — entries at
    masked-out points are unspecified; callers must apply y_mask. All three use
    the unbiased (fair) estimators so scores are independent of S.
    """
    S, R, M = samples.shape
    y_safe = np.where(y_mask[..., None], y_pad, 0.0)

    # CRPS per (point, var): sort-trick fair estimator.
    term1 = np.abs(samples[:, :, None, :] - y_safe[None]).mean(axis=0)   # (R,kmax,M)
    s_sorted = np.sort(samples, axis=0)
    i = np.arange(1, S + 1, dtype=np.float64)
    w = (2.0 * i - (S + 1)) / (S * (S - 1))
    term2 = np.tensordot(w, s_sorted, axes=(0, 0))                       # (R,M)
    crps_pt = term1 - term2[:, None, :]

    # Energy Score per point (scaled).
    s_e = samples / scale
    y_e = y_safe / scale
    n1 = np.linalg.norm(s_e[:, :, None, :] - y_e[None], axis=-1)         # (S,R,kmax)
    es_t1 = n1.mean(axis=0)                                              # (R,kmax)
    n2 = np.linalg.norm(s_e[:, None] - s_e[None], axis=-1)               # (S,S,R)
    es_t2 = 0.5 * n2.sum(axis=(0, 1)) / (S * (S - 1))                    # (R,)
    es_pt = es_t1 - es_t2[:, None]

    # Variogram Score (p=0.5) per point (scaled, debiased plug-in).
    d_s = np.abs(s_e[:, :, :, None] - s_e[:, :, None, :]) ** 0.5         # (S,R,M,M)
    exp_diff = d_s.mean(axis=0)                                          # (R,M,M)
    var_mean = ((d_s - exp_diff[None]) ** 2).sum(axis=0) / (S * (S - 1))
    y_diff = np.abs(y_e[:, :, :, None] - y_e[:, :, None, :]) ** 0.5      # (R,kmax,M,M)
    sq = (y_diff - exp_diff[:, None]) ** 2 - var_mean[:, None]
    triu = np.triu(np.ones((M, M), dtype=bool), k=1)
    vs_pt = (sq * triu).sum(axis=(-2, -1))                               # (R,kmax)

    return crps_pt, es_pt, vs_pt


class _TcondAccumulator:
    """Accumulates per-point tcond scores into horizon bins."""

    def __init__(self, n_bins: int, M: int):
        self.crps_sum = np.zeros((n_bins, M))
        self.es_sum   = np.zeros(n_bins)
        self.vs_sum   = np.zeros(n_bins)
        self.count    = np.zeros(n_bins)

    def add(self, samples, y_pad, y_mask, horizons, bins, scale):
        """samples (S,R,M); y_pad (R,kmax,M); y_mask (R,kmax); horizons (R,)."""
        crps_pt, es_pt, vs_pt = _tcond_point_scores(samples, y_pad, y_mask, scale)
        for r in range(samples.shape[1]):
            b = _tcond_bin_of(float(horizons[r]), bins)
            if b < 0:
                continue
            m = y_mask[r]
            k = int(m.sum())
            if k == 0:
                continue
            self.crps_sum[b] += crps_pt[r][m].sum(axis=0)
            self.es_sum[b]   += es_pt[r][m].sum()
            self.vs_sum[b]   += vs_pt[r][m].sum()
            self.count[b]    += k

    def result(self) -> dict:
        cnt = np.maximum(self.count, 1)
        out = {
            "tcond_crps":      self.crps_sum / cnt[:, None],
            "tcond_energy":    self.es_sum / cnt,
            "tcond_variogram": self.vs_sum / cnt,
            "tcond_counts":    self.count,
        }
        empty = self.count == 0
        out["tcond_crps"][empty]      = np.nan
        out["tcond_energy"][empty]    = np.nan
        out["tcond_variogram"][empty] = np.nan
        return out


def _tcond_group_points(x_np, t, M):
    """Rows having ground-truth points at time t, with NaN-padded point arrays.

    Returns (rows (R,), y_pad (R,kmax,M), y_mask (R,kmax)).
    """
    pts_mask = x_np[:, :, -1] == t                       # (B, T)
    rows = np.where(pts_mask.any(axis=1))[0]
    counts = pts_mask[rows].sum(axis=1)
    kmax = int(counts.max())
    R = rows.size
    y_pad  = np.full((R, kmax, M), np.nan)
    y_mask = np.zeros((R, kmax), dtype=bool)
    for ri, b in enumerate(rows):
        pts = x_np[b][pts_mask[b]][:, :M]
        y_pad[ri, :pts.shape[0]] = pts
        y_mask[ri, :pts.shape[0]] = True
    return rows, y_pad, y_mask


def compute_tcond_metrics_from_dist(decoded_dist, dm, x, tcond_bins, rng,
                                    n_samples: int = 50, es_scale=None) -> dict:
    """Exact-time conditional metrics for a distrax joint over (X, t).

    Conditions the predictive on every unique observed time step via
    `_conditional_data_dist_on_time` (handles bucketed, JointGaussianMixture
    and flat/nested GMM families, including the sqrt transform), samples the
    M-dim conditional, and scores against all ground-truth points sharing
    that t. Returns per-bin means + point counts (see module comment).
    """
    x_np  = np.asarray(x)
    dm_np = np.asarray(dm)
    B, T, D = x_np.shape
    M = D - 1
    last_dm = dm_np[:, :, -1].max(axis=1)                # (B,)
    scale = _tcond_prep_scale(es_scale, M)
    acc = _TcondAccumulator(len(tcond_bins), M)

    for t in np.unique(x_np[:, :, -1]):
        rows, y_pad, y_mask = _tcond_group_points(x_np, t, M)
        if rows.size == 0:
            continue
        rng, t_key = jax.random.split(rng)
        cond = _conditional_data_dist_on_time(decoded_dist, float(t), M)
        samples = np.asarray(
            cond.sample(seed=t_key, sample_shape=(n_samples,)),
            dtype=np.float64)                            # (S, B, M)
        acc.add(samples[:, rows], y_pad, y_mask,
                t - last_dm[rows], tcond_bins, scale)
    return acc.result()


def compute_tcond_metrics_from_gmm_np(
    weights, means, covs, dm, x, tcond_bins,
    n_samples: int = 50, es_scale=None, seed: int = 0,
    var_dims=None, fill_dim=None, fill_value=None, t_map=None,
    valid_rows=None,
) -> dict:
    """Exact-time conditional metrics for per-row numpy GMMs over (vars..., t).

    weights (B,K), means (B,K,Dg), covs (B,K,Dg,Dg) — the LAST Gaussian dim is
    time. The Gaussian's data dims map onto x's variable columns via
    `var_dims` (B, Dg-1) int (default: arange(Dg-1) for every row, i.e. the
    Gaussian covers all M vars in order).

    Optional per-row extras (for the GMM conditioning baseline):
      fill_dim/fill_value: (B,) — a constant column (the intervened variable
        at its do-value) inserted into the samples after conditioning.
      t_map: (mu_x, t_scale, mu_dm) arrays (B,) — observed time t is mapped to
        the Gaussian's internal time coordinate t_int=(t-mu_x)/t_scale+mu_dm
        before conditioning (the affine time correction of the baseline).
        Only the conditioning point is mapped; samples are data dims only.
      valid_rows: (B,) bool — rows whose GMM fit failed are skipped.

    The Schur conditional covariance does not depend on t, so its Cholesky is
    computed once per (row, component); per-t work is the mixture reweighting
    and the conditional means.
    """
    rng = np.random.default_rng(seed)
    x_np  = np.asarray(x, dtype=np.float64)
    dm_np = np.asarray(dm, dtype=np.float64)
    B, T, D = x_np.shape
    M = D - 1
    last_dm = dm_np[:, :, -1].max(axis=1)

    w   = np.asarray(weights, dtype=np.float64)          # (B, K)
    mu  = np.asarray(means,   dtype=np.float64)          # (B, K, Dg)
    cov = np.asarray(covs,    dtype=np.float64)          # (B, K, Dg, Dg)
    Dg = mu.shape[-1]
    Mg = Dg - 1                                          # Gaussian data dims
    if var_dims is None:
        var_dims = np.broadcast_to(np.arange(Mg), (B, Mg))
    var_dims = np.asarray(var_dims)
    if valid_rows is None:
        valid_rows = np.ones(B, dtype=bool)
    valid_rows = np.asarray(valid_rows, dtype=bool)

    # t-independent Schur pieces.
    mu_A   = mu[..., :Mg]                                # (B,K,Mg)
    mu_B   = mu[..., Mg]                                 # (B,K)
    cov_AA = cov[..., :Mg, :Mg]
    cov_AB = cov[..., :Mg, Mg]                           # (B,K,Mg)
    cov_BB = np.clip(cov[..., Mg, Mg], 1e-12, None)      # (B,K)
    cov_cond = (cov_AA
                - cov_AB[..., :, None] * cov_AB[..., None, :]
                / cov_BB[..., None, None]
                + 1e-9 * np.eye(Mg))
    # Guard failed rows before the Cholesky (their covs may be NaN).
    cov_cond_safe = np.where(valid_rows[:, None, None, None],
                             cov_cond, np.eye(Mg))
    L_cond = np.linalg.cholesky(cov_cond_safe)           # (B,K,Mg,Mg)

    scale = _tcond_prep_scale(es_scale, M)
    acc = _TcondAccumulator(len(tcond_bins), M)
    log_w = np.log(np.clip(w, 1e-300, None))

    for t in np.unique(x_np[:, :, -1]):
        rows, y_pad, y_mask = _tcond_group_points(x_np, t, M)
        keep = valid_rows[rows]
        rows, y_pad, y_mask = rows[keep], y_pad[keep], y_mask[keep]
        if rows.size == 0:
            continue

        # Per-row conditioning time (internal coordinates if t_map given).
        if t_map is not None:
            mu_x, t_scale, mu_dm = (np.asarray(a, dtype=np.float64)[rows]
                                    for a in t_map)
            t_int = (t - mu_x) / np.maximum(t_scale, 1e-9) + mu_dm   # (R,)
        else:
            t_int = np.full(rows.size, float(t))

        mu_B_r, cov_BB_r = mu_B[rows], cov_BB[rows]      # (R,K)
        log_p_t = (-0.5 * np.log(2 * np.pi * cov_BB_r)
                   - 0.5 * (t_int[:, None] - mu_B_r) ** 2 / cov_BB_r)
        log_wc = log_w[rows] + log_p_t
        log_wc -= logsumexp_np(log_wc, axis=-1, keepdims=True)
        w_cond = np.exp(log_wc)                          # (R,K)
        delta = (t_int[:, None] - mu_B_r) / cov_BB_r
        mu_cond = mu_A[rows] + cov_AB[rows] * delta[..., None]   # (R,K,Mg)

        # Sample the conditional mixture.
        R = rows.size
        u = rng.random((n_samples, R, 1))
        comp = (u > np.cumsum(w_cond, axis=-1)[None]).sum(axis=-1)  # (S,R)
        comp = np.clip(comp, 0, w_cond.shape[-1] - 1)
        r_idx = np.broadcast_to(np.arange(R), comp.shape)            # (S,R)
        eps = rng.standard_normal((n_samples, R, Mg))
        L_r = L_cond[rows]                                           # (R,K,Mg,Mg)
        smp = (mu_cond[r_idx, comp]
               + np.einsum("srij,srj->sri", L_r[r_idx, comp], eps))  # (S,R,Mg)

        # Scatter Gaussian data dims into the full M-var layout.
        full = np.full((n_samples, R, M), np.nan)
        full[:, np.arange(R)[:, None], var_dims[rows]] = smp
        if fill_dim is not None:
            fd = np.asarray(fill_dim)[rows]
            fv = np.asarray(fill_value, dtype=np.float64)[rows]
            full[:, np.arange(R), fd] = fv[None, :]

        acc.add(full, y_pad, y_mask, t - last_dm[rows], tcond_bins, scale)
    return acc.result()


def logsumexp_np(a, axis=None, keepdims=False):
    """Minimal numpy logsumexp (avoids importing scipy here)."""
    amax = np.max(a, axis=axis, keepdims=True)
    out = np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True)) + amax
    return out if keepdims else np.squeeze(out, axis=axis)


def compute_tcond_loo_oracle(x, dm, tcond_bins, es_scale=None,
                             min_group: int = 3) -> dict:
    """Exact-time LOO oracle floor for the tcond metrics.

    For every (row, time-step) group with at least `min_group` ground-truth
    realizations, each point is scored against the remaining points of the
    SAME time step using the same fair estimators (ensemble size n-1 >= 2 is
    required for the unbiased self-terms, hence min_group=3). Groups smaller
    than `min_group` are skipped — the returned `tcond_counts` therefore cover
    a SUBSET of the points the model metrics cover; compare per bin with that
    in mind.
    """
    x_np  = np.asarray(x, dtype=np.float64)
    dm_np = np.asarray(dm, dtype=np.float64)
    B, T, D = x_np.shape
    M = D - 1
    last_dm = dm_np[:, :, -1].max(axis=1)
    scale = _tcond_prep_scale(es_scale, M)
    acc = _TcondAccumulator(len(tcond_bins), M)

    for b in range(B):
        times = x_np[b, :, -1]
        for t in np.unique(times):
            grp = x_np[b, times == t, :M]                # (n, M)
            n = grp.shape[0]
            if n < min_group:
                continue
            # Leave-one-out ensembles: point i vs. the other n-1 points.
            loo = np.stack([np.delete(grp, i, axis=0) for i in range(n)],
                           axis=1)                       # (n-1, n, M)
            y_pad  = grp[:, None, :]                     # (n, 1, M)
            y_mask = np.ones((n, 1), dtype=bool)
            h = np.full(n, t - last_dm[b])
            acc.add(loo, y_pad, y_mask, h, tcond_bins, scale)
    return acc.result()


def print_tcond_summary(tcond_bins, crps_l, energy_l, variogram_l, counts_l):
    """End-of-run summary print for the tcond metrics (count-weighted)."""
    valid = [(c, e, v, n) for c, e, v, n in
             zip(crps_l, energy_l, variogram_l, counts_l)
             if c is not None and n is not None]
    if not valid:
        return
    cnt = np.asarray([n for *_, n in valid], dtype=np.float64)        # (b, nb)
    den = np.maximum(cnt.sum(axis=0), 1)
    en  = np.asarray([e for _, e, _, _ in valid], dtype=np.float64)
    vs  = np.asarray([v for _, _, v, _ in valid], dtype=np.float64)
    cr  = np.asarray([c for c, *_ in valid], dtype=np.float64)        # (b, nb, M)
    print(f"  -- exact-time conditional metrics (bins {tcond_bins}) --", flush=True)
    print(f"  tcond Energy per bin:    {np.nansum(en * cnt, axis=0) / den}", flush=True)
    print(f"  tcond Variogram per bin: {np.nansum(vs * cnt, axis=0) / den}", flush=True)
    crw = np.nansum(cr * cnt[..., None], axis=0) / den[:, None]
    print(f"  tcond CRPS per bin (B × M):\n{crw}", flush=True)
    print(f"  tcond points per bin:    {cnt.sum(axis=0).astype(int)}", flush=True)


def compute_horizon_binned_metrics_from_dist(
    decoded_dist,
    dm: jnp.ndarray,
    x: jnp.ndarray,
    horizon_bins,
    quantiles: jnp.ndarray,
    rng: jnp.ndarray,
    *,
    n_threshold_samples: int = 1000,
    n_score_samples: int = 200,
    es_scale: jnp.ndarray = None,
) -> dict:
    """Horizon-binned calibration + conditional CRPS + conditional Energy.

    For each (n, k) x-sample, horizon = x[n,k,-1] - max(dm[n,:,-1]) determines
    its bin. The decoded distribution is conditioned per *unique absolute time*
    in x (Schur / bucketed dispatch), then per-instance scores are routed into
    the right bin.

    Returns a dict with:
      outlier_fractions:  (Q, B) — fraction of x samples in bin b *outside* the
                          q-HPD region of p(X | time=t_{n,k}).
      cond_crps:          (B, M) — per-variable CRPS averaged within bin.
      cond_energy:        (B,)   — multivariate Energy Score averaged within bin.
      bin_counts:         (B,)   — number of x samples per bin (across all n).
      bin_edges:          list of (lo, hi) tuples.
    """
    if x.ndim != 3:
        raise ValueError("x must be (N, T, D)")
    N, T, D = x.shape
    M = D - 1
    B = len(horizon_bins)
    Q = quantiles.shape[0] if hasattr(quantiles, "shape") else len(quantiles)
    quantiles_np = np.asarray(quantiles, dtype=np.float64)

    bin_idx, _ = _horizon_bin_assignment(dm, x, horizon_bins)       # (N, T)
    times_x_np = np.asarray(x[:, :, -1])                             # (N, T)
    x_vars_np  = np.asarray(x[..., :M])                              # (N, T, M)

    # Running accumulators
    # inside_counts = np.zeros((Q, B), dtype=np.float64)   # coverage-with-quantiles disabled
    total_counts  = np.zeros((B,),    dtype=np.int64)
    # crps_sums     = np.zeros((B, M),  dtype=np.float64)
    es_sums       = np.zeros((B,),    dtype=np.float64)
    vs_sums       = np.zeros((B,),    dtype=np.float64)

    if es_scale is not None:
        es_scale_j = jnp.asarray(es_scale[:M], dtype=jnp.float32)
        es_scale_j = jnp.where(es_scale_j < 1e-8, 1.0, es_scale_j)
    else:
        es_scale_j = jnp.ones((M,), dtype=jnp.float32)

    # q_levels = (1.0 - jnp.asarray(quantiles_np, dtype=jnp.float32)) * 100.0

    unique_ts = np.unique(times_x_np)
    for t in unique_ts:
        rng, s_rng = jax.random.split(rng, 2)
        cond = _conditional_data_dist_on_time(decoded_dist, float(t), M)

        # Find all (n, k) where x[n, k, -1] == t and bin_idx[n, k] != -1
        mask_t = (times_x_np == float(t)) & (bin_idx != -1)               # (N, T)
        if not mask_t.any():
            continue
        n_idx, k_idx = np.nonzero(mask_t)                                 # (P,)
        b_for_p   = bin_idx[n_idx, k_idx]                                 # (P,)
        x_for_p   = x_vars_np[n_idx, k_idx]                               # (P, M)
        n_idx_j   = jnp.asarray(n_idx)
        x_for_p_j = jnp.asarray(x_for_p)

        # # ----- coverage-with-quantiles (outlier-fraction HPD) disabled -----
        # # Thresholds: sample under cond, log_prob, take quantiles per batch.
        # thr_samples = cond.sample(seed=t_rng,
        #                           sample_shape=(n_threshold_samples,))   # (S, N, M)
        # lp_thr = jax.vmap(cond.log_prob)(thr_samples).T                   # (N, S)
        # thresholds = jnp.percentile(lp_thr, q_levels, axis=1)             # (Q, N)
        # thr_for_p_j = thresholds[:, n_idx_j]                              # (Q, P)
        # lp_obs_j = _gather_mixture_at_indices(cond, n_idx_j).log_prob(
        #     x_for_p_j)                                                     # (P,)
        # inside_j = lp_obs_j[None, :] >= thr_for_p_j                       # (Q, P)

        # --- Scoring samples for CRPS / Energy. Stay on device. ---
        score_samples = cond.sample(seed=s_rng,
                                    sample_shape=(n_score_samples,))      # (S, N, M)
        s_for_p_j = score_samples[:, n_idx_j, :]                          # (S, P, M)
        # crps_p_j = _crps_per_var_sort(s_for_p_j, x_for_p_j)               # (P, M)
        es_p_j   = _energy_score_jax(s_for_p_j, x_for_p_j, es_scale_j)    # (P,)
        vs_p_j   = _variogram_score_jax(s_for_p_j, x_for_p_j, es_scale_j) # (P,)

        # One host transfer per t for the per-p arrays we need to bin.
        # inside_np = np.asarray(inside_j)                                  # (Q, P)
        # crps_p_np = np.asarray(crps_p_j)                                  # (P, M)
        es_p_np   = np.asarray(es_p_j)                                    # (P,)
        vs_p_np   = np.asarray(vs_p_j)                                    # (P,)

        for b in range(B):
            sel_b = (b_for_p == b)
            if not sel_b.any():
                continue
            total_counts[b]      += int(sel_b.sum())
            # inside_counts[:, b]  += inside_np[:, sel_b].sum(axis=1)
            # crps_sums[b]         += crps_p_np[sel_b].sum(axis=0)
            es_sums[b]           += es_p_np[sel_b].sum()
            vs_sums[b]           += vs_p_np[sel_b].sum()

    # Finalize
    # outlier_fractions = np.full((Q, B), np.nan, dtype=np.float64)
    # cond_crps         = np.full((B, M), np.nan, dtype=np.float64)
    cond_energy       = np.full((B,),    np.nan, dtype=np.float64)
    cond_variogram    = np.full((B,),    np.nan, dtype=np.float64)
    for b in range(B):
        if total_counts[b] > 0:
            # outlier_fractions[:, b] = 1.0 - inside_counts[:, b] / total_counts[b]
            # cond_crps[b]            = crps_sums[b] / total_counts[b]
            cond_energy[b]          = es_sums[b]   / total_counts[b]
            cond_variogram[b]       = vs_sums[b]   / total_counts[b]

    return {
        # "outlier_fractions": jnp.asarray(outlier_fractions),
        # "cond_crps":         jnp.asarray(cond_crps),
        "cond_energy":       jnp.asarray(cond_energy),
        "cond_variogram":    jnp.asarray(cond_variogram),
        "bin_counts":        jnp.asarray(total_counts),
        "bin_edges":         list(horizon_bins),
    }


def _gather_mixture_at_indices(mix, n_idx: jnp.ndarray):
    """Rebuild a distrax MixtureSameFamily, gathering params at batch indices.

    Supports inner components of type MultivariateNormalFullCovariance (legacy
    GMM path) and MultivariateNormalTri (bucketed path). The result has
    batch_shape (P,) where P = n_idx.shape[0].
    """
    import distrax
    n_idx = jnp.asarray(n_idx)
    probs = mix.mixture_distribution.probs[n_idx]            # (P, K)
    inner = mix.components_distribution
    if isinstance(inner, distrax.MultivariateNormalFullCovariance):
        loc = inner.loc[n_idx]
        cov = inner.covariance()[n_idx]
        new_inner = distrax.MultivariateNormalFullCovariance(
            loc=loc, covariance_matrix=cov)
    elif isinstance(inner, distrax.MultivariateNormalTri):
        loc = inner.loc[n_idx]
        scale_tri = inner.scale_tri[n_idx]
        new_inner = distrax.MultivariateNormalTri(
            loc=loc, scale_tri=scale_tri, is_lower=True)
    else:
        from distributions import SqrtSquaredMVN
        if isinstance(inner, SqrtSquaredMVN):
            base = inner._base
            loc = base.loc[n_idx]
            scale_tri = base.scale_tri[n_idx]
            new_base = distrax.MultivariateNormalTri(
                loc=loc, scale_tri=scale_tri, is_lower=True)
            new_inner = SqrtSquaredMVN(new_base)
        else:
            raise TypeError(
                f"Unsupported inner components type {type(inner).__name__} for "
                f"horizon-binned eval — expected MVN-FullCov, MVN-Tri, or "
                f"SqrtSquaredMVN.")
    return distrax.MixtureSameFamily(
        distrax.Categorical(probs=probs), new_inner)


def _per_instance_logprob(cond, n_idx: np.ndarray, x_vals: jnp.ndarray) -> np.ndarray:
    """cond[n_idx[p]].log_prob(x_vals[p]) for each p, returned as numpy (P,)."""
    gathered = _gather_mixture_at_indices(cond, jnp.asarray(n_idx))
    return np.asarray(gathered.log_prob(jnp.asarray(x_vals)))


# ---------------------------------------------------------------------------
# Descendant / non-descendant split utilities
# ---------------------------------------------------------------------------

def _get_descendants(adj, node):
    """BFS descendants of `node` in adjacency matrix (adj[i,j]=1 means i→j).

    Returns a set of int indices (excludes `node` itself).
    """
    adj = np.asarray(adj)
    n = adj.shape[0]
    desc, visited, queue = set(), {node}, [node]
    while queue:
        cur = queue.pop(0)
        if cur != node:
            desc.add(cur)
        for child in range(n):
            if adj[cur, child] == 1 and child not in visited:
                visited.add(child)
                queue.append(child)
    return desc


def _split_dims_for_row(iv_row, graph_row, M: int, split: str):
    """Return a tuple of variable indices (subset of range(M)) for one batch row.

    split ∈ {"full", "desc", "nondesc"}. Excludes the intervened variable from
    both desc and nondesc (matches reference repo evaluate_model.py:244).
    """
    iv_arr = np.asarray(iv_row)
    int_idx = int(np.argmax(np.abs(iv_arr[:M])))
    if split == "full":
        return tuple(range(M))
    desc = _get_descendants(graph_row, int_idx)
    obs = set(range(M))
    desc_obs = desc & obs
    if split == "desc":
        return tuple(sorted(desc_obs))
    if split == "nondesc":
        return tuple(sorted(obs - desc_obs - {int_idx}))
    raise ValueError(f"unknown split {split!r}")


def _group_rows_by_dims(iv, graphs, M: int, split: str) -> dict:
    """Group batch row indices by the tuple of dims that defines `split` for
    that row. Empty-dim groups are skipped by callers."""
    iv_np = np.asarray(iv)
    g_np  = np.asarray(graphs)
    groups: dict = {}
    for b in range(iv_np.shape[0]):
        dims = _split_dims_for_row(iv_np[b], g_np[b], M, split)
        groups.setdefault(dims, []).append(b)
    return groups


def _gather_and_marginalize(decoded_dist, row_indices, var_dims, M: int):
    """Build a dist with batch_shape=(G,), event_shape=(|var_dims|+1,) by
    selecting batch rows `row_indices` and marginalizing onto var_dims + [M]
    (time always kept as the last event dim).

    Supports the bucketed-components path and the legacy GMM path (which may be
    a nested two-level mixture; flattened first).
    """
    import distrax
    rows = jnp.asarray(np.asarray(row_indices), dtype=jnp.int32)

    if _is_bucketed_components(decoded_dist):
        inner = decoded_dist.components_distribution  # batch_shape: (B,) or (B, S)
        outer_probs = decoded_dist.mixture_distribution.probs[rows]
        # Slice batch axis 0 of inner params, then marginalize variable axis.
        means_b = inner._means[rows]
        A_b     = inner._A[rows]
        L_b     = inner._cov_tril[rows]
        idx = jnp.asarray(var_dims, dtype=jnp.int32)
        means_sub = jnp.take(means_b, idx, axis=-1)
        A_sub     = jnp.take(A_b,     idx, axis=-1)
        cov_full  = L_b @ jnp.swapaxes(L_b, -1, -2)
        cov_sub   = jnp.take(jnp.take(cov_full, idx, axis=-2), idx, axis=-1)
        d_sub     = len(var_dims)
        eye_j     = 1e-6 * jnp.eye(d_sub, dtype=cov_sub.dtype)
        L_sub     = jnp.linalg.cholesky(cov_sub + eye_j)
        # Need BucketedJointGaussianUniform — load lazily to avoid a hard dep
        # at module import time.
        import sys, importlib.util, os
        if "distributions" not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                "distributions", os.path.join(_TS_DIR, "distributions.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.modules["distributions"] = mod
        from distributions import BucketedJointGaussianUniform
        new_inner = BucketedJointGaussianUniform(
            means_sub, L_sub, A_sub, inner._t_min, inner._t_max,
            transform=inner._transform)
        return distrax.MixtureSameFamily(
            distrax.Categorical(probs=outer_probs), new_inner)

    # Legacy GMM path (possibly nested two-level mixture).
    flat = _flatten_nested_mixture(decoded_dist)
    mvn  = flat.components_distribution
    probs = flat.mixture_distribution.probs[rows]                  # (G, K)
    loc   = mvn.loc[rows]                                          # (G, K, D)
    cov   = mvn.covariance()[rows]                                 # (G, K, D, D)
    dims_with_time = jnp.asarray(list(var_dims) + [M], dtype=jnp.int32)
    loc_sub = jnp.take(loc, dims_with_time, axis=-1)
    cov_sub = jnp.take(jnp.take(cov, dims_with_time, axis=-2),
                       dims_with_time, axis=-1)
    return distrax.MixtureSameFamily(
        distrax.Categorical(probs=probs),
        distrax.MultivariateNormalFullCovariance(
            loc=loc_sub, covariance_matrix=cov_sub))


# ---------------------------------------------------------------------------
# Split metric drivers
# ---------------------------------------------------------------------------

_SPLITS = ("full", "desc", "nondesc")


def _iter_split_groups(iv, graphs, M: int):
    """Yield (split_name, groups_dict) for each of full / desc / nondesc."""
    for split in _SPLITS:
        yield split, _group_rows_by_dims(iv, graphs, M, split)


# ---------------------------------------------------------------------------
# Numpy params extraction & per-group GMM helpers (fast path for splits)
# ---------------------------------------------------------------------------

SPLIT_TOP_K = None
"""Number of top-weighted mixture components to keep per batch row in the numpy
split path, or None to disable pruning entirely (keep ALL components). Pruning
drops low-weight components, which underestimates the marginal density and
inflates the split NLL for high-component nested mixtures; with None the split
metrics use the full, un-pruned distribution at the cost of more compute."""


def _topk_components(probs, *param_arrays, k_top):
    """Keep top-`k_top` components per row by weight. Re-normalizes probs.

    probs: (G, K). Each `param_arrays[j]` has shape (G, K, ...) — gathered along
    axis 1 by the same indices.
    Returns (probs_top, *param_arrays_top), each with K → k_top in axis 1.
    If `k_top` is None, returns the inputs unchanged (no pruning).
    """
    G, K = probs.shape
    if k_top is None or K <= k_top:
        return (probs,) + tuple(param_arrays)
    # Top-k_top indices per row (unsorted is fine).
    top_idx = np.argpartition(-probs, k_top - 1, axis=-1)[:, :k_top]   # (G, k_top)
    gidx = np.arange(G)[:, None]
    probs_top = probs[gidx, top_idx]
    probs_top = probs_top / np.maximum(probs_top.sum(axis=-1, keepdims=True), 1e-30)
    out = [probs_top]
    for arr in param_arrays:
        out.append(arr[gidx, top_idx])
    return tuple(out)


def _extract_gmm_params_np(decoded_dist) -> dict:
    """Extract decoded_dist parameters into numpy once per batch.

    Returns one of:
      {"type": "legacy", "probs": (B, K), "loc": (B, K, D), "cov": (B, K, D, D)}
      {"type": "bucketed", "probs": (B, S), "means": (B, S, K, D),
       "cov_tril": (B, S, K, D, D), "A": (B, S, K, D),
       "t_min": float, "t_max": float, "transform": str}
    """
    if _is_bucketed_components(decoded_dist):
        inner = decoded_dist.components_distribution
        return {
            "type":     "bucketed",
            "probs":    np.asarray(decoded_dist.mixture_distribution.probs),
            "means":    np.asarray(inner._means),
            "cov_tril": np.asarray(inner._cov_tril),
            "A":        np.asarray(inner._A),
            "t_min":    float(np.asarray(inner._t_min)),
            "t_max":    float(np.asarray(inner._t_max)),
            "transform": inner._transform,
        }
    if _is_joint_gmm(decoded_dist):
        # JointGaussianMixture exposes its flat joint (Y, t) params directly; the
        # transform tells _legacy_logpdf_group whether to sqrt the data cols.
        w, m, c = decoded_dist.gmm_params()
        return {
            "type":  "legacy",
            "probs": np.asarray(w),
            "loc":   np.asarray(m),
            "cov":   np.asarray(c),
            "transform": decoded_dist.transform,
        }
    flat = _flatten_nested_mixture(decoded_dist)
    return {
        "type":  "legacy",
        "probs": np.asarray(flat.mixture_distribution.probs),
        "loc":   np.asarray(flat.components_distribution.loc),
        "cov":   np.asarray(flat.components_distribution.covariance()),
        "transform": "identity",
    }


def _precompute_chol_inv(cov):
    """Cholesky factor + L⁻¹ + log|det Σ|, with small jitter.

    cov: (..., D, D). Returns:
        L:       (..., D, D)
        L_inv:   (..., D, D)
        log_det: (...,)
    Precomputing L_inv lets the per-query MVN logpdf use einsum (vectorized
    matrix-vector product) instead of LAPACK per-element solves, which is
    decisive when many query points share the same Σ.
    """
    D = cov.shape[-1]
    L = np.linalg.cholesky(cov + 1e-6 * np.eye(D, dtype=cov.dtype))
    L_inv = np.linalg.inv(L)
    log_det = 2.0 * np.log(np.abs(np.diagonal(L, axis1=-2, axis2=-1))).sum(axis=-1)
    return L, L_inv, log_det


def _mvn_logpdf_precomp(x, mean, L_inv, log_det):
    """log N(x | mean, Σ) with precomputed L_inv = chol(Σ)⁻¹.

    Shapes (broadcastable on leading axes; last axis is D):
        x:        (..., D)
        mean:     (..., D)
        L_inv:    (..., D, D)
        log_det:  (...,)
    Returns (...,) log probs (broadcast of the leading axes).
    """
    D = x.shape[-1]
    diff = x - mean                                          # (..., D)
    sol = np.einsum("...ij,...j->...i", L_inv, diff)         # (..., D)
    quad = (sol ** 2).sum(axis=-1)
    return -0.5 * (D * np.log(2.0 * np.pi) + log_det + quad)


def _mvn_logpdf_batched(x, mean, cov):
    """log N(x | mean, cov). Allocates per call — only for one-shot use."""
    _, L_inv, log_det = _precompute_chol_inv(cov)
    return _mvn_logpdf_precomp(x, mean, L_inv, log_det)


def _legacy_logpdf_group(params, rows, dims_with_time, x_sub):
    """Legacy GMM mean log p(x_sub) for a group of rows.

    rows:           list[int] of length G
    dims_with_time: list[int] of length d' = |var_dims| + 1
    x_sub:          (G, T, d') numpy
    Returns (G, T) numpy log probs.

    Cholesky is computed ONCE per (G, K) component, not per (G, K, T).
    """
    rows = np.asarray(rows)
    dims = np.asarray(dims_with_time)
    probs = params["probs"][rows]                            # (G, K)
    loc   = params["loc"][rows][:, :, dims]                  # (G, K, d')
    cov   = params["cov"][rows][:, :, dims[:, None], dims[None, :]]  # (G, K, d', d')
    probs, loc, cov = _topk_components(probs, loc, cov, k_top=SPLIT_TOP_K)
    _, L_inv, log_det = _precompute_chol_inv(cov)            # (G, K, d', d'), (G, K)

    # Data transform: the joint Gaussian models (Y_data, t) with Y=sqrt(X). x_sub's
    # last col is time (untouched); sqrt the data cols and add the Jacobian.
    transform = params.get("transform", "identity")
    log_jac = 0.0
    if transform == "sqrt":
        x_data = x_sub[..., :-1]
        x_data_safe = np.maximum(x_data, 1e-12)
        x_sub = np.concatenate([np.sqrt(x_data_safe), x_sub[..., -1:]], axis=-1)
        log_jac = -np.sum(np.log(2.0) + 0.5 * np.log(x_data_safe), axis=-1)  # (G, T)

    # MVN logpdf via precomputed L_inv over (G, K, T) using einsum:
    diff = x_sub[:, None, :, :] - loc[:, :, None, :]         # (G, K, T, d')
    sol = np.einsum("gkij,gktj->gkti", L_inv, diff)          # (G, K, T, d')
    quad = (sol ** 2).sum(axis=-1)                            # (G, K, T)
    D = dims.shape[0]
    lp_per_k = -0.5 * (D * np.log(2.0 * np.pi)
                       + log_det[:, :, None] + quad)         # (G, K, T)
    log_w = np.log(np.maximum(probs, 1e-15))[:, :, None]
    lp = scipy_logsumexp(lp_per_k + log_w, axis=1)           # (G, T)
    if transform == "sqrt":
        in_pos = np.all(x_data > 0, axis=-1)                 # (G, T)
        lp = np.where(in_pos, lp + log_jac, -np.inf)
    return lp


def _bucketed_logpdf_group(params, rows, var_dims, x_vars, t_arr):
    """Bucketed mean log p(x_vars, t) for a group of rows.

    rows:    list[int] of length G
    var_dims: list[int] of length |d|
    x_vars:  (G, T, |d|) — observations of selected variables at each t.
    t_arr:   (G, T)       — time stamps per (row, t).
    Returns (G, T) log probs.

    Cholesky is computed ONCE per (G, S, K), then gathered by bucket index.
    """
    rows = np.asarray(rows)
    vd   = np.asarray(var_dims)
    means    = params["means"][rows]            # (G, S, K, D)
    L_full   = params["cov_tril"][rows]         # (G, S, K, D, D) full-D chol
    A_full   = params["A"][rows]                # (G, S, K, D)
    probs    = params["probs"][rows]            # (G, S)
    # Prune outer mixture (over S) to top-SPLIT_TOP_K per row.
    probs, means, L_full, A_full = _topk_components(
        probs, means, L_full, A_full, k_top=SPLIT_TOP_K)
    tmin     = params["t_min"]
    tmax     = params["t_max"]
    K        = means.shape[2]
    delta    = (tmax - tmin) / K
    means_v  = means[..., vd]                    # (G, S, K, |d|)
    A_v      = A_full[..., vd]                   # (G, S, K, |d|)
    cov_full = np.einsum("...ij,...kj->...ik", L_full, L_full)  # (G, S, K, D, D)
    cov_v    = cov_full[..., vd[:, None], vd[None, :]]           # (G, S, K, |d|, |d|)
    # Precompute marginal Cholesky + L⁻¹ once per (G, S, K).
    _, L_inv_v, log_det_v = _precompute_chol_inv(cov_v)          # (G, S, K, |d|, |d|), (G, S, K)
    # Bucket per (G, T).
    bucket = np.clip(((t_arr - tmin) / delta).astype(np.int64), 0, K - 1)  # (G, T)
    c_bk   = tmin + (bucket + 0.5) * delta                                  # (G, T)
    G, T = bucket.shape
    S = means_v.shape[1]
    d = means_v.shape[-1]
    gidx = np.arange(G)[:, None, None]
    sidx = np.arange(S)[None, :, None]
    bidx = bucket[:, None, :]                                # (G, 1, T) broadcasts
    means_t   = means_v[gidx, sidx, bidx]                    # (G, S, T, |d|)
    A_t       = A_v[gidx, sidx, bidx]                        # (G, S, T, |d|)
    L_inv_t   = L_inv_v[gidx, sidx, bidx]                    # (G, S, T, |d|, |d|)
    log_det_t = log_det_v[gidx, sidx, bidx]                  # (G, S, T)
    t_delta = (t_arr - c_bk)[:, None, :, None]               # (G, 1, T, 1)
    shifted = means_t + A_t * t_delta                        # (G, S, T, |d|)
    # log p(x_vars | s, t) — mirror BucketedJointGaussianUniform.log_prob transform
    transform = params.get("transform", "identity")
    if transform == "sqrt":
        x_safe  = np.maximum(x_vars, 1e-12)
        x_in    = np.sqrt(x_safe)                                          # (G, T, |d|)
        log_jac = -np.sum(np.log(2.0) + 0.5 * np.log(x_safe), axis=-1)   # (G, T)
        in_pos  = np.all(x_vars > 0, axis=-1)                             # (G, T)
    else:
        x_in = x_vars
    x_e = np.broadcast_to(x_in[:, None, :, :], (G, S, T, d))
    lp_x = _mvn_logpdf_precomp(x_e, shifted, L_inv_t, log_det_t)  # (G, S, T)
    if transform == "sqrt":
        lp_x = np.where(in_pos[:, None, :], lp_x + log_jac[:, None, :], -np.inf)
    log_p_t = -np.log(tmax - tmin)
    in_supp = (t_arr >= tmin) & (t_arr <= tmax)
    lp_xt = lp_x + log_p_t
    lp_xt = np.where(in_supp[:, None, :], lp_xt, -np.inf)
    log_w = np.log(np.maximum(probs, 1e-15))[:, :, None]     # (G, S, 1)
    return scipy_logsumexp(lp_xt + log_w, axis=1)            # (G, T)


def _legacy_sample_group(params, rows, dims_with_time, n_samples, rng):
    """Sample n_samples from the marginal GMM per row in `rows`.

    Returns (G, n_samples, d') numpy samples.
    """
    rows = np.asarray(rows)
    dims = np.asarray(dims_with_time)
    probs = params["probs"][rows]                            # (G, K)
    loc   = params["loc"][rows][:, :, dims]                  # (G, K, d')
    cov   = params["cov"][rows][:, :, dims[:, None], dims[None, :]]  # (G, K, d', d')
    probs, loc, cov = _topk_components(probs, loc, cov, k_top=SPLIT_TOP_K)
    G, K, d = loc.shape
    eye   = 1e-6 * np.eye(d, dtype=cov.dtype)
    L     = np.linalg.cholesky(cov + eye)                    # (G, K, d, d)
    # Sample component per (G, n)
    cum = np.cumsum(probs, axis=-1)
    u   = rng.random(size=(G, n_samples))
    comp = (u[..., None] > cum[:, None, :]).sum(axis=-1)     # (G, n)
    eps = rng.standard_normal(size=(G, n_samples, d))
    # Gather (G, n, d, d) Ls and (G, n, d) means
    gidx = np.arange(G)[:, None]
    L_g  = L[gidx, comp]                                     # (G, n, d, d)
    m_g  = loc[gidx, comp]                                   # (G, n, d)
    samples = m_g + np.einsum("gnij,gnj->gni", L_g, eps)
    return samples


def _bucketed_sample_group(params, rows, var_dims, n_samples, rng):
    """Sample n_samples from the bucketed marginal per row.

    Returns (G, n_samples, |d|+1) numpy samples (variables + time).
    """
    rows = np.asarray(rows)
    vd   = np.asarray(var_dims)
    probs    = params["probs"][rows]
    means    = params["means"][rows]
    A_full   = params["A"][rows]
    L_full   = params["cov_tril"][rows]
    probs, means, L_full, A_full = _topk_components(
        probs, means, L_full, A_full, k_top=SPLIT_TOP_K)
    means_v  = means[..., vd]                                 # (G, S, K, |d|)
    A_v      = A_full[..., vd]                                # (G, S, K, |d|)
    cov_full = np.einsum("...ij,...kj->...ik", L_full, L_full)
    cov_v    = cov_full[..., vd[:, None], vd[None, :]]        # (G, S, K, |d|, |d|)
    eye      = 1e-6 * np.eye(len(vd), dtype=cov_v.dtype)
    L_v      = np.linalg.cholesky(cov_v + eye)                # (G, S, K, |d|, |d|)
    tmin     = params["t_min"]
    tmax     = params["t_max"]
    K        = means_v.shape[2]
    delta    = (tmax - tmin) / K

    G = rows.shape[0]
    # Outer sample (S).
    cum_s = np.cumsum(probs, axis=-1)
    u_s   = rng.random(size=(G, n_samples))
    s_idx = (u_s[..., None] > cum_s[:, None, :]).sum(axis=-1)  # (G, n)
    # Uniform time → bucket index.
    t = rng.uniform(tmin, tmax, size=(G, n_samples))
    k_idx = np.clip(((t - tmin) / delta).astype(np.int64), 0, K - 1)
    c_k = tmin + (k_idx + 0.5) * delta
    # Gather per (G, n) the (s_idx, k_idx) parameters.
    gidx = np.arange(G)[:, None]
    m_g   = means_v[gidx, s_idx, k_idx]                       # (G, n, |d|)
    A_g   = A_v[gidx, s_idx, k_idx]                           # (G, n, |d|)
    L_g   = L_v[gidx, s_idx, k_idx]                           # (G, n, |d|, |d|)
    shifted = m_g + A_g * (t - c_k)[..., None]                # (G, n, |d|)
    eps = rng.standard_normal(size=(G, n_samples, len(vd)))
    y = shifted + np.einsum("gnij,gnj->gni", L_g, eps)
    if params["transform"] == "sqrt":
        y = y * y
    return np.concatenate([y, t[..., None]], axis=-1)         # (G, n, |d|+1)


def _split_logpdf_group(params, rows, var_dims, x_sub, t_arr, M):
    """Dispatch wrapper. x_sub: (G, T, |d|) variable cols; t_arr: (G, T)."""
    if params["type"] == "bucketed":
        return _bucketed_logpdf_group(params, rows, var_dims, x_sub, t_arr)
    dims_with_time = list(var_dims) + [M]
    x_full = np.concatenate([x_sub, t_arr[..., None]], axis=-1)
    return _legacy_logpdf_group(params, rows, dims_with_time, x_full)


def _setup_logpdf_group(params, rows, var_dims, M):
    """Pre-extract per-group params for repeated logpdf calls (used by coverage
    so Cholesky/L_inv are computed once, not per (obs, samples) pair)."""
    rows = np.asarray(rows)
    if params["type"] == "bucketed":
        vd = np.asarray(var_dims)
        means    = params["means"][rows]
        L_full   = params["cov_tril"][rows]
        A_full   = params["A"][rows]
        probs    = params["probs"][rows]
        probs, means, L_full, A_full = _topk_components(
            probs, means, L_full, A_full, k_top=SPLIT_TOP_K)
        means_v  = means[..., vd]
        A_v      = A_full[..., vd]
        cov_full = np.einsum("...ij,...kj->...ik", L_full, L_full)
        cov_v    = cov_full[..., vd[:, None], vd[None, :]]
        _, L_inv_v, log_det_v = _precompute_chol_inv(cov_v)
        return {
            "kind": "bucketed",
            "means_v": means_v, "A_v": A_v,
            "L_inv_v": L_inv_v, "log_det_v": log_det_v,
            "log_w": np.log(np.maximum(probs, 1e-15)),
            "t_min": params["t_min"], "t_max": params["t_max"],
            "K": means.shape[2], "d": means_v.shape[-1],
            "delta": (params["t_max"] - params["t_min"]) / means.shape[2],
            "transform": params.get("transform", "identity"),
        }
    dims = np.asarray(list(var_dims) + [M])
    probs = params["probs"][rows]
    loc   = params["loc"][rows][:, :, dims]
    cov   = params["cov"][rows][:, :, dims[:, None], dims[None, :]]
    probs, loc, cov = _topk_components(probs, loc, cov, k_top=SPLIT_TOP_K)
    _, L_inv, log_det = _precompute_chol_inv(cov)
    return {
        "kind": "legacy",
        "loc": loc, "L_inv": L_inv, "log_det": log_det,
        "log_w": np.log(np.maximum(probs, 1e-15)),
        "D": dims.shape[0],
    }


def _eval_logpdf_setup(setup, x_sub, t_arr):
    """Evaluate log p with a pre-extracted setup. Inputs:
        x_sub: (G, T, |d|)
        t_arr: (G, T)
    Returns (G, T)."""
    if setup["kind"] == "legacy":
        loc, L_inv, log_det = setup["loc"], setup["L_inv"], setup["log_det"]
        D = setup["D"]
        x_full = np.concatenate([x_sub, t_arr[..., None]], axis=-1)
        diff = x_full[:, None, :, :] - loc[:, :, None, :]
        sol = np.einsum("gkij,gktj->gkti", L_inv, diff)
        quad = (sol ** 2).sum(axis=-1)
        lp_per_k = -0.5 * (D * np.log(2.0 * np.pi) + log_det[:, :, None] + quad)
        return scipy_logsumexp(lp_per_k + setup["log_w"][:, :, None], axis=1)
    # bucketed
    means_v   = setup["means_v"]
    A_v       = setup["A_v"]
    L_inv_v   = setup["L_inv_v"]
    log_det_v = setup["log_det_v"]
    tmin, tmax = setup["t_min"], setup["t_max"]
    K, d, delta = setup["K"], setup["d"], setup["delta"]
    bucket = np.clip(((t_arr - tmin) / delta).astype(np.int64), 0, K - 1)
    c_bk = tmin + (bucket + 0.5) * delta
    G, T = bucket.shape
    S = means_v.shape[1]
    gidx = np.arange(G)[:, None, None]
    sidx = np.arange(S)[None, :, None]
    bidx = bucket[:, None, :]
    means_t   = means_v[gidx, sidx, bidx]
    A_t       = A_v[gidx, sidx, bidx]
    L_inv_t   = L_inv_v[gidx, sidx, bidx]
    log_det_t = log_det_v[gidx, sidx, bidx]
    t_delta = (t_arr - c_bk)[:, None, :, None]
    shifted = means_t + A_t * t_delta
    transform = setup.get("transform", "identity")
    if transform == "sqrt":
        x_safe  = np.maximum(x_sub, 1e-12)
        x_in    = np.sqrt(x_safe)
        log_jac = -np.sum(np.log(2.0) + 0.5 * np.log(x_safe), axis=-1)  # (G, T)
        in_pos  = np.all(x_sub > 0, axis=-1)                             # (G, T)
    else:
        x_in = x_sub
    x_e = np.broadcast_to(x_in[:, None, :, :], (G, S, T, d))
    lp_x = _mvn_logpdf_precomp(x_e, shifted, L_inv_t, log_det_t)
    if transform == "sqrt":
        lp_x = np.where(in_pos[:, None, :], lp_x + log_jac[:, None, :], -np.inf)
    log_p_t = -np.log(tmax - tmin)
    in_supp = (t_arr >= tmin) & (t_arr <= tmax)
    lp_xt = lp_x + log_p_t
    lp_xt = np.where(in_supp[:, None, :], lp_xt, -np.inf)
    return scipy_logsumexp(lp_xt + setup["log_w"][:, :, None], axis=1)


def _split_sample_group(params, rows, var_dims, n_samples, rng, M):
    """Dispatch wrapper. Returns (G, n, |d|+1) samples (variables + time)."""
    if params["type"] == "bucketed":
        return _bucketed_sample_group(params, rows, var_dims, n_samples, rng)
    dims_with_time = list(var_dims) + [M]
    return _legacy_sample_group(params, rows, dims_with_time, n_samples, rng)


# ---------------------------------------------------------------------------
# Numpy split drivers (replace the JAX-based ones above)
# ---------------------------------------------------------------------------

def compute_split_nll_from_dist(decoded_dist, x, iv, graphs) -> dict:
    """Mean NLL over (vars-in-split, time) per row, averaged across rows.

    Pure-numpy implementation: extracts GMM params once, then groups rows by
    dim-tuple and scores each group with vectorized MVN logpdf in numpy.
    """
    x_np = np.asarray(x)
    M = x_np.shape[-1] - 1
    params = _extract_gmm_params_np(decoded_dist)
    out = {}
    for split, groups in _iter_split_groups(iv, graphs, M):
        total_sum, total_elems = 0.0, 0
        for dims, rows in groups.items():
            if not dims:
                continue
            vd = list(dims)
            x_sub = x_np[rows][:, :, vd]                     # (G, T, |d|)
            t_arr = x_np[rows][:, :, M]                      # (G, T)
            lp = _split_logpdf_group(params, rows, vd, x_sub, t_arr, M)  # (G, T)
            total_sum   += float(np.sum(lp))
            total_elems += int(lp.size)
        out[split] = (float(-total_sum / total_elems)
                      if total_elems > 0 else float("nan"))
    return out


def _crps_per_var_np(samples, y):
    """Per-variable CRPS via the sort trick — unbiased (fair) estimator.
    samples: (S, P, M), y: (P, M). Returns (P, M). Matches
    `_crps_per_var_sort` numerically."""
    S = samples.shape[0]
    term1 = np.mean(np.abs(samples - y[None, :, :]), axis=0)
    s_sorted = np.sort(samples, axis=0)
    i = np.arange(1, S + 1, dtype=samples.dtype)
    weights = (2.0 * i - (S + 1)) / (S * (S - 1))
    term2 = np.sum(weights[:, None, None] * s_sorted, axis=0)
    return term1 - term2


def compute_split_crps_from_samples(samples, x, iv, graphs) -> dict:
    """Per-row mean CRPS over the split's variables + time; averaged across rows."""
    samples_np = np.asarray(samples)
    x_np = np.asarray(x)
    M = x_np.shape[-1] - 1
    out = {}
    for split, groups in _iter_split_groups(iv, graphs, M):
        weighted_sum, row_count = 0.0, 0
        for dims, rows in groups.items():
            if not dims:
                continue
            vd_t = list(dims) + [M]                                     # vars + time
            rows_np = np.asarray(rows)
            # samples: (S, B, D) → (S, G, |d|+1); x: (B, T, D) → (G, T, |d|+1)
            s_sub = samples_np[:, rows_np][:, :, vd_t]                 # (S, G, |d|+1)
            x_sub = x_np[rows_np][:, :, vd_t]                          # (G, T, |d|+1)
            # CRPS per (G, T, |d|): repeat the sort-trick estimator over T
            # by flattening time-as-replicates.
            S, G, D_ = s_sub.shape
            # broadcast samples over T: (S, G, T, |d|) vs y (G, T, |d|)
            # → reshape to (S, G*T, |d|), y → (G*T, |d|)
            s_rep = np.broadcast_to(s_sub[:, :, None, :], (S, G, x_sub.shape[1], D_))
            s_flat = s_rep.reshape(S, G * x_sub.shape[1], D_)
            y_flat = x_sub.reshape(G * x_sub.shape[1], D_)
            crps_flat = _crps_per_var_np(s_flat, y_flat)               # (G*T, |d|)
            mean_crps = float(np.mean(crps_flat))                       # over (G, T, |d|)
            weighted_sum += mean_crps * len(rows)
            row_count    += len(rows)
        out[split] = weighted_sum / row_count if row_count else float("nan")
    return out


def _energy_score_np(samples, y, scale=None):
    """Multivariate Energy Score (β=1). samples: (S, P, M), y: (P, M).
    Returns (P,)."""
    if scale is not None:
        s = samples / scale
        y = y / scale
    else:
        s = samples
    S = s.shape[0]
    norm1 = np.linalg.norm(s - y[None, :, :], axis=-1)                  # (S, P)
    term1 = np.mean(norm1, axis=0)                                       # (P,)
    diff = s[:, None, :, :] - s[None, :, :, :]                          # (S, S, P, M)
    norm2 = np.linalg.norm(diff, axis=-1)
    # Unbiased: ordered pairs s != s'.
    term2 = 0.5 * np.sum(norm2, axis=(0, 1)) / (S * (S - 1))             # (P,)
    return term1 - term2


def _variogram_score_np(samples, y, scale=None, p=0.5):
    """Variogram Score (order p). samples: (S, P, D), y: (P, D). Returns (P,)."""
    if scale is not None:
        s = samples / scale
        y = y / scale
    else:
        s = samples
    S = s.shape[0]
    d_s = np.abs(s[:, :, :, None] - s[:, :, None, :]) ** p           # (S, P, D, D)
    exp_diff = np.mean(d_s, axis=0)                                   # (P, D, D)
    # Debias the plug-in square: subtract the Var(d̄) estimate so the
    # expected score is independent of ensemble size S.
    var_mean = np.sum((d_s - exp_diff[None]) ** 2, axis=0) / (S * (S - 1))
    y_diff = np.abs(y[:, :, None] - y[:, None, :]) ** p              # (P, D, D)
    sq = (y_diff - exp_diff) ** 2 - var_mean                          # (P, D, D)
    D_ = s.shape[-1]
    mask = np.triu(np.ones((D_, D_), dtype=bool), k=1)
    return np.sum(sq * mask[None], axis=(-2, -1))                     # (P,)


def compute_split_energy_from_samples(samples, x, iv, graphs,
                                       scale=None) -> dict:
    """Energy Score restricted to the split's variables + time, same scaling as joint."""
    samples_np = np.asarray(samples)
    x_np = np.asarray(x)
    M = x_np.shape[-1] - 1
    scale_np = None
    if scale is not None:
        scale_np = np.asarray(scale)                                    # full D incl. time
        scale_np = np.where(scale_np < 1e-8, 1.0, scale_np)
    out = {}
    for split, groups in _iter_split_groups(iv, graphs, M):
        weighted_sum, row_count = 0.0, 0
        for dims, rows in groups.items():
            if not dims:
                continue
            vd_t = list(dims) + [M]                                     # vars + time
            rows_np = np.asarray(rows)
            s_sub = samples_np[:, rows_np][:, :, vd_t]                 # (S, G, |d|+1)
            x_sub = x_np[rows_np][:, :, vd_t]                          # (G, T, |d|+1)
            S, G, D_ = s_sub.shape
            s_rep = np.broadcast_to(s_sub[:, :, None, :],
                                    (S, G, x_sub.shape[1], D_))
            s_flat = s_rep.reshape(S, G * x_sub.shape[1], D_)
            y_flat = x_sub.reshape(G * x_sub.shape[1], D_)
            scl = None if scale_np is None else scale_np[vd_t]
            es = _energy_score_np(s_flat, y_flat, scale=scl)
            weighted_sum += float(np.mean(es)) * len(rows)
            row_count    += len(rows)
        out[split] = weighted_sum / row_count if row_count else float("nan")
    return out


def compute_split_variogram_from_samples(samples, x, iv, graphs,
                                          scale=None, time_origin=None) -> dict:
    """Variogram Score restricted to the split's variables + time, same scaling as joint.

    `time_origin`: optional (B,) array; if provided, last_dm is subtracted from
    the time column of both samples and x before scoring (same as the joint
    variogram path). Required for cross-variable-time terms to be comparable.
    """
    samples_np = np.asarray(samples)
    x_np = np.asarray(x)
    M = x_np.shape[-1] - 1
    scale_np = None
    if scale is not None:
        scale_np = np.asarray(scale)                                    # full D incl. time
        scale_np = np.where(scale_np < 1e-8, 1.0, scale_np)
    to_np = None if time_origin is None else np.asarray(time_origin)   # (B,)
    out = {}
    for split, groups in _iter_split_groups(iv, graphs, M):
        weighted_sum, row_count = 0.0, 0
        for dims, rows in groups.items():
            if not dims:
                continue
            vd_t = list(dims) + [M]                                     # vars + time
            rows_np = np.asarray(rows)
            s_sub = samples_np[:, rows_np][:, :, vd_t].copy()          # (S, G, |d|+1)
            x_sub = x_np[rows_np][:, :, vd_t].copy()                   # (G, T, |d|+1)
            if to_np is not None:
                origin_g = to_np[rows_np]                               # (G,)
                s_sub[:, :, -1] -= origin_g[None, :]
                x_sub[:, :, -1] -= origin_g[:, None]
            S, G, D_ = s_sub.shape
            s_rep = np.broadcast_to(s_sub[:, :, None, :],
                                    (S, G, x_sub.shape[1], D_))
            s_flat = s_rep.reshape(S, G * x_sub.shape[1], D_)
            y_flat = x_sub.reshape(G * x_sub.shape[1], D_)
            scl = None if scale_np is None else scale_np[vd_t]
            vs = _variogram_score_np(s_flat, y_flat, scale=scl)
            weighted_sum += float(np.mean(vs)) * len(rows)
            row_count    += len(rows)
        out[split] = weighted_sum / row_count if row_count else float("nan")
    return out


def compute_split_joint_coverage_from_dist(decoded_dist, x, iv, graphs,
                                            quantiles, rng=None,
                                            n_samples: int = 200) -> dict:
    """Joint HPD coverage of the split's marginal joint (vars + time), numpy.

    `rng` is accepted for API compatibility but ignored — a numpy
    `default_rng` is used internally (seed=0 for determinism unless overridden).
    """
    x_np = np.asarray(x)
    q_np = np.asarray(quantiles, dtype=np.float64)
    M = x_np.shape[-1] - 1
    Q = q_np.shape[0]
    seed = 0
    if rng is not None:
        try:
            seed = int(np.asarray(jax.random.key_data(rng)).sum())
        except Exception:
            seed = 0
    np_rng = np.random.default_rng(seed)
    params = _extract_gmm_params_np(decoded_dist)
    out = {}
    for split, groups in _iter_split_groups(iv, graphs, M):
        weighted = np.zeros(Q, dtype=np.float64)
        total_rows = 0
        for dims, rows in groups.items():
            if not dims:
                continue
            vd = list(dims)
            # Set up the marginal once, then eval at obs & samples.
            setup = _setup_logpdf_group(params, rows, vd, M)
            x_sub = x_np[rows][:, :, vd]
            t_arr = x_np[rows][:, :, M]
            lp_obs = _eval_logpdf_setup(setup, x_sub, t_arr)
            sm = _split_sample_group(params, rows, vd, n_samples, np_rng, M)
            s_vars = sm[..., :-1]
            s_time = sm[..., -1]
            lp_samp = _eval_logpdf_setup(setup, s_vars, s_time)
            # Per-quantile thresholds + inside check.
            thresholds = np.percentile(
                lp_samp, (1.0 - q_np) * 100.0, axis=1)                # (Q, G)
            inside = lp_obs[None, :, :] >= thresholds[..., None]      # (Q, G, T)
            jc = np.mean(inside, axis=(1, 2))                          # (Q,)
            weighted += jc * len(rows)
            total_rows += len(rows)
        out[split] = (weighted / total_rows).tolist() if total_rows else \
                     [float("nan")] * Q
    return out


def compute_split_ate_from_samples(samples: jnp.ndarray, dm: jnp.ndarray,
                                    x: jnp.ndarray, iv: jnp.ndarray,
                                    graphs) -> dict:
    """ATE MAE/RMSE split into full/desc/nondesc using the desc mask.

    Mirrors the per-variable ATE in `compute_ate_from_samples`: the predicted
    mean over samples is compared to the empirical x-mean, and the absolute /
    squared errors are aggregated under the chosen mask.

    Returns:
      {
        "full":    {"ate_mae": ..., "ate_rmse": ...},
        "desc":    {"ate_mae": ..., "ate_rmse": ...},
        "nondesc": {"ate_mae": ..., "ate_rmse": ...},
      }
    """
    M = x.shape[-1] - 1
    samples_f = samples.astype(jnp.float32)
    leading = tuple(range(samples_f.ndim - 2))
    pred_mean_full = jnp.mean(samples_f, axis=leading)[:, :M]      # (B, M)
    dm_mean = jnp.mean(dm[:, :, :M].astype(jnp.float32), axis=1)
    x_mean  = jnp.mean(x[:, :, :M].astype(jnp.float32), axis=1)
    ate_true = x_mean - dm_mean                                    # (B, M)
    ate_pred = pred_mean_full - dm_mean                            # (B, M)
    err     = ate_pred - ate_true
    abs_err = jnp.abs(err)
    sq_err  = err ** 2

    iv_np = np.asarray(iv)
    g_np  = np.asarray(graphs)
    B = iv_np.shape[0]
    desc_mask = np.zeros((B, M), dtype=bool)
    nondesc_mask = np.zeros((B, M), dtype=bool)
    full_mask = np.ones((B, M), dtype=bool)
    for b in range(B):
        int_idx = int(np.argmax(np.abs(iv_np[b, :M])))
        desc = _get_descendants(g_np[b], int_idx) & set(range(M))
        nondesc = set(range(M)) - desc - {int_idx}
        for j in desc:
            desc_mask[b, j] = True
        for j in nondesc:
            nondesc_mask[b, j] = True

    abs_err_np = np.asarray(abs_err)
    sq_err_np  = np.asarray(sq_err)

    def _mae_rmse(mask):
        if not mask.any():
            return {"ate_mae": float("nan"), "ate_rmse": float("nan")}
        return {
            "ate_mae":  float(np.mean(abs_err_np[mask])),
            "ate_rmse": float(np.sqrt(np.mean(sq_err_np[mask]))),
        }

    return {
        "full":    _mae_rmse(full_mask),
        "desc":    _mae_rmse(desc_mask),
        "nondesc": _mae_rmse(nondesc_mask),
    }
