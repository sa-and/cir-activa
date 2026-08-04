"""Custom joint distribution for bucketed (data, time) modeling.

Per latent z, the decoder emits K bucket parameter sets {μ_k, A_k, Σ_k} along
with global support bounds (t_min, t_max). The joint density is

    p(X, t) = Uniform(t; t_min, t_max) * N(X; μ_{k(t)} + A_{k(t)}·(t - c_{k(t)}), Σ_{k(t)})

where k(t) = floor((t - t_min) / Δ) is a deterministic hard routing into K
equal-width buckets and c_k = t_min + (k + 0.5)·Δ is each bucket's center.

The data conditional therefore varies with t through bucket selection plus a
linear-in-t shift inside each bucket; the time marginal is exact uniform.
"""

import jax
import jax.numpy as jnp
import distrax


def _mvn_tril_logpdf(value, mean, scale_tril):
    """Log-density of N(mean, scale_tril @ scale_tril.T) at value.

    Broadcasts over leading dims. value/mean: (..., D); scale_tril: (..., D, D).
    """
    D = value.shape[-1]
    diff = (value - mean)[..., None]                                  # (..., D, 1)
    solved = jax.scipy.linalg.solve_triangular(scale_tril, diff, lower=True)
    quad = jnp.sum(solved.squeeze(-1) ** 2, axis=-1)                  # (...,)
    diag = jnp.diagonal(scale_tril, axis1=-2, axis2=-1)               # (..., D)
    log_det = 2.0 * jnp.sum(jnp.log(jnp.abs(diag) + 1e-30), axis=-1)  # (...,)
    return -0.5 * (D * jnp.log(2.0 * jnp.pi) + log_det + quad)


class BucketedJointGaussianUniform(distrax.Distribution):
    """Joint distribution over (X, t) with hard time-bucket routing.

    Per query (X, t):
        k = floor((t - t_min) / Δ), clipped to [0, K-1]
        c_k = t_min + (k + 0.5)·Δ
        p(X | t) = N(μ_k + A_k·(t - c_k), Σ_k)
        p(t)     = 1 / (t_max - t_min)   on support, 0 outside

    Off-support t triggers a hard penalty (-inf log-density). Training data is
    assumed to lie in support; the clip on k means sampling never goes off-support.

    Tensor shapes (B = arbitrary leading batch dims):
        means:     (B, K, D)
        cov_tril:  (B, K, D, D)        lower-triangular Cholesky factor
        A:         (B, K, D)
        t_min, t_max: scalars (model-level constants)
        event_shape: (D + 1,)
        batch_shape: B
    """

    def __init__(self, means, cov_tril, A, t_min, t_max, transform: str = "identity"):
        self._means = means
        self._cov_tril = cov_tril
        self._A = A
        self._t_min = jnp.asarray(t_min, dtype=means.dtype)
        self._t_max = jnp.asarray(t_max, dtype=means.dtype)
        K = means.shape[-2]
        D = means.shape[-1]
        self._K = K
        self._D = D
        self._delta = (self._t_max - self._t_min) / K
        self._event_shape_ = (D + 1,)
        self._batch_shape_ = means.shape[:-2]
        self._dtype_ = means.dtype
        if transform not in ("identity", "sqrt"):
            raise ValueError(f"transform must be 'identity' or 'sqrt', got {transform!r}")
        self._transform = transform

    # ---- Distrax boilerplate ----
    @property
    def event_shape(self):
        return self._event_shape_

    @property
    def batch_shape(self):
        return self._batch_shape_

    @property
    def dtype(self):
        return self._dtype_

    # ---- Helpers ----
    def _bucket_index(self, t):
        """t: scalar-per-position array (no trailing event dim).
        Returns int32 array of the same shape, values in [0, K-1]."""
        idx = jnp.floor((t - self._t_min) / self._delta).astype(jnp.int32)
        return jnp.clip(idx, 0, self._K - 1)

    def _bucket_center(self, idx):
        """idx: (...,) int -> (...,) float in original time units."""
        return self._t_min + (idx.astype(self._dtype_) + 0.5) * self._delta

    def _gather_bucket_params(self, k):
        """Given bucket index k with shape broadcastable to batch_shape, gather
        μ_k, L_k, A_k. Output leading shape = broadcast(k.shape, batch_shape).

        Returns:
            μ_k: (out_lead, D)
            L_k: (out_lead, D, D)
            A_k: (out_lead, D)
        """
        out_lead = jnp.broadcast_shapes(k.shape, self._batch_shape_)
        K, D = self._K, self._D
        means_b = jnp.broadcast_to(self._means, out_lead + (K, D))
        A_b = jnp.broadcast_to(self._A, out_lead + (K, D))
        cov_b = jnp.broadcast_to(self._cov_tril, out_lead + (K, D, D))
        k_b = jnp.broadcast_to(k, out_lead)

        k_for_md = k_b[..., None, None]                     # (..., 1, 1)
        k_for_cov = k_b[..., None, None, None]              # (..., 1, 1, 1)

        μ_k = jnp.take_along_axis(means_b, k_for_md, axis=-2).squeeze(-2)
        A_k = jnp.take_along_axis(A_b, k_for_md, axis=-2).squeeze(-2)
        L_k = jnp.take_along_axis(cov_b, k_for_cov, axis=-3).squeeze(-3)
        return μ_k, L_k, A_k

    # ---- Main API ----
    def log_prob(self, value):
        """value: (..., D + 1). Returns log p(value) with shape (...,).

        With transform='sqrt', the Gaussian parameters describe Y = sqrt(X);
        log p_X(X) = log p_Y(sqrt(X)) + sum_i [-log 2 - 0.5 log X_i]  (Jacobian).
        """
        X = value[..., : self._D]                                     # (..., D)
        t = value[..., -1]                                            # (...,)
        k = self._bucket_index(t)                                     # (...,)
        c_k = self._bucket_center(k)                                  # (...,)
        μ_k, L_k, A_k = self._gather_bucket_params(k)                 # broadcast w/ X
        shifted = μ_k + A_k * (t - c_k)[..., None]                    # (..., D)

        if self._transform == "sqrt":
            X_safe = jnp.maximum(X, 1e-12)
            Y = jnp.sqrt(X_safe)
            log_jac = -jnp.sum(jnp.log(2.0) + 0.5 * jnp.log(X_safe), axis=-1)
            log_x = _mvn_tril_logpdf(Y.astype(jnp.float32),
                                     shifted.astype(jnp.float32),
                                     L_k.astype(jnp.float32))
            log_x = log_x + log_jac.astype(log_x.dtype)
            # Hard penalty for non-positive observations (off-support under sqrt).
            in_pos = jnp.all(X > 0, axis=-1)
            log_x = jnp.where(in_pos, log_x, -jnp.inf)
        else:
            log_x = _mvn_tril_logpdf(X.astype(jnp.float32),
                                     shifted.astype(jnp.float32),
                                     L_k.astype(jnp.float32))

        log_t = -jnp.log(self._t_max - self._t_min)
        in_support = (t >= self._t_min) & (t <= self._t_max)
        log_t_masked = jnp.where(in_support, log_t, -jnp.inf)
        return log_x + log_t_masked

    def _sample_n(self, key, n):
        """Returns samples of shape (n, *batch_shape, D + 1)."""
        k_t, k_x = jax.random.split(key)
        out_shape = (n,) + self._batch_shape_
        t = jax.random.uniform(k_t, shape=out_shape,
                               minval=self._t_min, maxval=self._t_max,
                               dtype=jnp.float32).astype(self._dtype_)
        k = self._bucket_index(t)
        c_k = self._bucket_center(k)
        μ_k, L_k, A_k = self._gather_bucket_params(k)
        shifted = μ_k + A_k * (t - c_k)[..., None]
        eps = jax.random.normal(k_x, shape=out_shape + (self._D,),
                                dtype=jnp.float32).astype(self._dtype_)
        Y = shifted + jnp.einsum("...ij,...j->...i", L_k, eps)
        if self._transform == "sqrt":
            # Square back to data space; this also enforces positivity.
            X = Y * Y
        else:
            X = Y
        return jnp.concatenate([X, t[..., None]], axis=-1)

    def sample_and_log_prob(self, seed, sample_shape=()):
        s = self.sample(seed=seed, sample_shape=sample_shape)
        return s, self.log_prob(s)

    # ---- Convenience: closed-form conditional p(X | t) ----
    def conditional_data_given_time(self, t):
        """Returns a distribution over X conditional on time t.

        - transform='identity': distrax.MultivariateNormalTri (loc, scale_tri, is_lower)
        - transform='sqrt':     SqrtSquaredMVN — Y = sqrt(X) is MVN, samples
                                returned in X-space, log_prob applies Jacobian.

        t: scalar or array broadcastable with batch_shape.
        """
        t_arr = jnp.asarray(t, dtype=self._dtype_)
        k = self._bucket_index(t_arr)
        c_k = self._bucket_center(k)
        μ_k, L_k, A_k = self._gather_bucket_params(k)
        shifted = μ_k + A_k * (t_arr - c_k)[..., None]
        base = distrax.MultivariateNormalTri(
            loc=shifted.astype(jnp.float32),
            scale_tri=L_k.astype(jnp.float32),
            is_lower=True,
        )
        if self._transform == "sqrt":
            return SqrtSquaredMVN(base)
        return base

    def marginalize_vars(self, var_dims):
        """Restrict the variable axis to `var_dims` (list of int indices in [0, D)).

        Keeps the time dimension (uniform on [t_min, t_max]) and the per-bucket
        Gaussian structure intact, but slices means/A and recomputes the
        Cholesky factor of the marginal covariance Σ[dims][:, dims].
        """
        var_dims = list(var_dims)
        if len(var_dims) == 0:
            raise ValueError("var_dims must be non-empty")
        idx = jnp.asarray(var_dims, dtype=jnp.int32)
        means_sub = jnp.take(self._means, idx, axis=-1)            # (..., K, |d|)
        A_sub     = jnp.take(self._A,     idx, axis=-1)            # (..., K, |d|)
        cov_full  = self._cov_tril @ jnp.swapaxes(self._cov_tril, -1, -2)
        cov_sub   = jnp.take(jnp.take(cov_full, idx, axis=-2), idx, axis=-1)
        d_sub     = len(var_dims)
        eye_j     = 1e-6 * jnp.eye(d_sub, dtype=cov_sub.dtype)
        L_sub     = jnp.linalg.cholesky(cov_sub + eye_j)
        return BucketedJointGaussianUniform(
            means_sub, L_sub, A_sub, self._t_min, self._t_max,
            transform=self._transform)

    def conditional_mean_given_time(self, t):
        """Closed-form E[X | t]: (..., D).

        With transform='sqrt' this returns E[Y² | t] = μ² + diag(Σ) where Y~MVN,
        not the raw bucket mean — i.e., the true mean of the implied data-space
        distribution.
        """
        t_arr = jnp.asarray(t, dtype=self._dtype_)
        k = self._bucket_index(t_arr)
        c_k = self._bucket_center(k)
        μ_k, L_k, A_k = self._gather_bucket_params(k)
        shifted = μ_k + A_k * (t_arr - c_k)[..., None]
        if self._transform == "sqrt":
            Sigma_diag = jnp.sum(L_k * L_k, axis=-1)  # diag of L L^T
            return shifted * shifted + Sigma_diag
        return shifted


class JointGaussianMixture(distrax.Distribution):
    """Joint GMM over (X, t) with an optional data-space transform, encapsulated.

    Mirrors `BucketedJointGaussianUniform`'s role for the per-z GMM decoder: ALL
    transform logic (sqrt of the data dims, the change-of-variables Jacobian,
    positivity, squaring back on sampling, and the time-conditional) lives inside
    this class, so the loss/eval just call `.log_prob` / `.sample` /
    `.conditional_data_given_time` and never see the transform — exactly the
    mechanism the bucket decoder already uses.

    The K Gaussian components model the joint `(Y_data, t)` where, with
    transform='sqrt', `Y_data = sqrt(X_data)` (the time dim is never transformed).
    The linear data/time scale is already baked into `means`/`covs` (raw units),
    so there is no separate linear Jacobian — only the nonlinear sqrt one.

    Shapes (B = arbitrary leading batch dims):
        weights: (B, K)
        means:   (B, K, D + 1)            last event dim is time
        covs:    (B, K, D + 1, D + 1)
        event_shape: (D + 1,); batch_shape: B
    """

    def __init__(self, weights, means, covs, n_data: int, transform: str = "identity"):
        if transform not in ("identity", "sqrt"):
            raise ValueError(f"transform must be 'identity' or 'sqrt', got {transform!r}")
        self._weights = weights
        self._means = means
        self._covs = covs
        self._D = n_data
        self._transform = transform
        self._event_shape_ = (means.shape[-1],)
        self._batch_shape_ = weights.shape[:-1]
        self._dtype_ = means.dtype
        self._base = distrax.MixtureSameFamily(
            distrax.Categorical(probs=weights.astype(jnp.float32)),
            distrax.MultivariateNormalFullCovariance(
                loc=means.astype(jnp.float32),
                covariance_matrix=covs.astype(jnp.float32)),
        )

    # ---- Distrax boilerplate ----
    @property
    def event_shape(self):
        return self._event_shape_

    @property
    def batch_shape(self):
        return self._batch_shape_

    @property
    def dtype(self):
        return self._dtype_

    # ---- Param accessors (for numpy-side eval extraction) ----
    @property
    def transform(self):
        return self._transform

    @property
    def n_data(self):
        return self._D

    def gmm_params(self):
        """(weights (B,K), means (B,K,D+1), covs (B,K,D+1,D+1)) of the JOINT in
        Y-space (Y_data = sqrt(X_data) when transform='sqrt')."""
        return self._weights, self._means, self._covs

    def mixture_weight_entropy(self):
        """Entropy of the categorical mixture weights (per batch element) — the
        decoder-mixture diagnostic. Transform-invariant (it's over the weights)."""
        return self._base.mixture_distribution.entropy()

    # ---- Main API ----
    def log_prob(self, value):
        """log p_X(value), value: (..., D + 1). With sqrt, applies the data-dim
        change of variables: log p_X = log p_{Y,t}([sqrt(X), t]) - Σ_data(log2 + ½logX)."""
        if self._transform == "sqrt":
            X = value[..., : self._D]
            t = value[..., self._D:]
            X_safe = jnp.maximum(X, 1e-12)
            Y = jnp.concatenate([jnp.sqrt(X_safe), t], axis=-1)
            log_jac = -jnp.sum(jnp.log(2.0) + 0.5 * jnp.log(X_safe), axis=-1)
            lp = self._base.log_prob(Y.astype(jnp.float32)) + log_jac.astype(jnp.float32)
            in_pos = jnp.all(X > 0, axis=-1)
            return jnp.where(in_pos, lp, -jnp.inf)
        return self._base.log_prob(value.astype(jnp.float32))

    def _sample_n(self, key, n):
        """Samples in X-space: (n, *batch_shape, D + 1). With sqrt, squares the
        data dims back (also enforces positivity)."""
        s = self._base._sample_n(key, n)
        if self._transform == "sqrt":
            X = s[..., : self._D] ** 2
            t = s[..., self._D:]
            return jnp.concatenate([X, t], axis=-1)
        return s

    def sample_and_log_prob(self, seed, sample_shape=()):
        s = self.sample(seed=seed, sample_shape=sample_shape)
        return s, self.log_prob(s)

    # ---- Time-conditional p(X | t) via Schur complement (encapsulated) ----
    def _condition_on_time(self, t):
        """Schur-condition each joint component on time=t. Returns
        (w_cond (B,K), mu_cond (B,K,D), cov_cond (B,K,D,D)) over the DATA dims
        (in Y-space when transform='sqrt')."""
        M = self._D
        w = self._weights.astype(jnp.float32)
        mu = self._means.astype(jnp.float32)
        cov = self._covs.astype(jnp.float32)
        t = jnp.asarray(t, dtype=jnp.float32)

        mu_A = mu[..., :M]
        mu_B = mu[..., M]
        cov_AA = cov[..., :M, :M]
        cov_AB = cov[..., :M, M]
        cov_BB = cov[..., M, M]

        log_p_t = jax.scipy.stats.norm.logpdf(
            t, loc=mu_B, scale=jnp.sqrt(jnp.clip(cov_BB, 1e-12)))
        log_w = jnp.log(jnp.clip(w, 1e-40)) + log_p_t
        log_w -= jax.nn.logsumexp(log_w, axis=-1, keepdims=True)
        w_cond = jnp.exp(log_w)

        delta = (t - mu_B) / jnp.clip(cov_BB, 1e-12)
        mu_cond = mu_A + cov_AB * delta[..., None]
        outer = (cov_AB[..., :, None] * cov_AB[..., None, :] /
                 jnp.clip(cov_BB[..., None, None], 1e-12))
        cov_cond = cov_AA - outer + 1e-5 * jnp.eye(M)
        return w_cond, mu_cond, cov_cond

    def conditional_data_given_time(self, t):
        """p(X | t) as a distrax MixtureSameFamily over the M=D data dims. With
        sqrt the components are SqrtSquaredMVN(MVN-Tri); else MVN-FullCov."""
        w_cond, mu_cond, cov_cond = self._condition_on_time(t)
        if self._transform == "sqrt":
            L = jnp.linalg.cholesky(cov_cond)
            base = distrax.MultivariateNormalTri(loc=mu_cond, scale_tri=L, is_lower=True)
            inner = SqrtSquaredMVN(base)
        else:
            inner = distrax.MultivariateNormalFullCovariance(
                loc=mu_cond, covariance_matrix=cov_cond)
        return distrax.MixtureSameFamily(distrax.Categorical(probs=w_cond), inner)

    def conditional_mean_given_time(self, t):
        """E[X | t]: (..., D). With sqrt this is the mean of Y²=X, i.e.
        Σ_k w_k (μ_k² + diag Σ_k); else Σ_k w_k μ_k."""
        w_cond, mu_cond, cov_cond = self._condition_on_time(t)
        if self._transform == "sqrt":
            comp_mean = mu_cond * mu_cond + jnp.diagonal(cov_cond, axis1=-2, axis2=-1)
        else:
            comp_mean = mu_cond
        return jnp.sum(w_cond[..., None] * comp_mean, axis=-2)


class SqrtSquaredMVN(distrax.Distribution):
    """Distribution over X where Y = sqrt(X) is a given MultivariateNormalTri.

    Forward: X = Y² (elementwise). The +sqrt branch is used for inverse, so the
    underlying MVN is expected to put most mass on positive Y (typical when
    fitting non-negative processes like CIR).
    """
    def __init__(self, base_mvn):
        self._base = base_mvn

    @property
    def event_shape(self):
        return self._base.event_shape

    @property
    def batch_shape(self):
        return self._base.batch_shape

    @property
    def dtype(self):
        return self._base.dtype

    def _sample_n(self, key, n):
        Y = self._base._sample_n(key, n)
        return Y * Y

    def log_prob(self, X):
        X_safe = jnp.maximum(X, 1e-12)
        Y = jnp.sqrt(X_safe)
        log_base = self._base.log_prob(Y)
        log_jac = -jnp.sum(jnp.log(2.0) + 0.5 * jnp.log(X_safe), axis=-1)
        out = log_base + log_jac.astype(log_base.dtype)
        in_pos = jnp.all(X > 0, axis=-1)
        return jnp.where(in_pos, out, -jnp.inf)

    def sample_and_log_prob(self, seed, sample_shape=()):
        s = self.sample(seed=seed, sample_shape=sample_shape)
        return s, self.log_prob(s)

    # Distrax MixtureSameFamily uses .mean() in some paths; provide closed form.
    def mean(self):
        loc = self._base.loc
        scale = self._base.scale_tri if hasattr(self._base, "scale_tri") else None
        if scale is None:
            # Fallback via covariance
            cov = self._base.covariance()
            diag = jnp.diagonal(cov, axis1=-2, axis2=-1)
        else:
            diag = jnp.sum(scale * scale, axis=-1)
        return loc * loc + diag
