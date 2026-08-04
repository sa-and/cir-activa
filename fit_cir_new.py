

# === Minimal CIR MLE in JAX (Poisson-mixture, NaN-safe) ======================
from typing import Tuple, Dict
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from jax import lax
from jax.scipy.special import gammaln, logsumexp
import distrax
import functools

# -----------------------------------------------------------------------------
# (Optional) prefer double precision
jax.config.update("jax_enable_x64", True)
# jax.config.update("jax_disable_jit", True)
# jax.config.update("jax_debug_nans", True)

Array = jnp.ndarray

# -----------------------------------------------------------------------------
# Parametrization: u=(a,b,c) -> (kappa,theta,sigma) with Feller-safe sigma
# kappa = softplus(a) > 0
# theta = softplus(b) > 0
# sigma = sqrt(2*kappa*theta) * sigmoid(c) in (0, sqrt(2*kappa*theta))
def pack_params(u: Array) -> Tuple[Array, Array, Array]:
    a, b, c = u
    kappa = jax.nn.softplus(a) + 1e-12 #0.02 #
    theta = jax.nn.softplus(b) + 1e-12
    sigma =  jax.nn.softplus(c) + 1e-12 #jnp.sqrt(2.0 * kappa * theta) * jax.nn.sigmoid(c)# 
    return kappa, theta, sigma

def inv_softplus(y: Array) -> Array:
    y = jnp.clip(y, 1e-12, 1e12)
    return jnp.log(jnp.expm1(y))

def logit(p: Array) -> Array:
    p = jnp.clip(p, 1e-9, 1 - 1e-9)
    return jnp.log(p) - jnp.log1p(-p)

# -----------------------------------------------------------------------------
# Central χ² log-pdf (df=nu)
def _logpdf_chi2_central(y: Array, nu: Array) -> Array:
    y = jnp.maximum(y, 1e-300)
    return ((nu/2 - 1) * jnp.log(y)
            - 0.5 * y
            - (nu/2) * jnp.log(2.0)
            - gammaln(nu/2))

# Noncentral χ² log-pdf via Poisson mixture (exact; J terms)
def _logpdf_ncx2_poisson(y: Array, nu: Array, lam: Array, J: int = 128) -> Array:
    # Shapes: y, nu, lam -> (T,) or scalars; result -> (T,)
    y = jnp.maximum(y, 1e-300)

    # Basis over the Poisson mixture terms
    j = jnp.arange(J, dtype=y.dtype)[:, None]  # (J,1)

    # Broadcast nu and lam along the J dimension in a scalar/1D-safe way
    nu_b  = jnp.expand_dims(nu, 0)             # (1,T) if nu is (T,), else (1,)
    lam_b = jnp.expand_dims(lam, 0)            # (1,T) or (1,)
    y_b   = jnp.expand_dims(y, 0)              # (1,T) or (1,)

    # Noncentral chi-square mixture degrees of freedom for each j
    nuj = nu_b + 2.0 * j                       # (J,T) via broadcasting (or (J,1) which broadcasts later)

    # log Poisson weights: -lam/2 + j*log(lam/2) - log(j!)
    log_lam2 = jnp.where(lam > 0, jnp.log(lam * 0.5), -jnp.inf)  # (T,) or scalar
    log_lam2_b = jnp.expand_dims(log_lam2, 0)                    # (1,T) or (1,)
    j_term = j * log_lam2_b
    j_term = jnp.where(j == 0, 0.0, j_term)  # keep j=0 term finite even if log_lam2 is -inf
    logw = -0.5 * lam_b + j_term - gammaln(j + 1.0)              # (J,T) broadcasting

    # central chi-square log-pdf for each j-component
    logf = _logpdf_chi2_central(y_b, nuj)                         # (J,T) broadcasting

    # log-sum-exp over mixture components j
    return logsumexp(logw + logf, axis=0)                         # (T,)


# -----------------------------------------------------------------------------
# NaN-safe exact transition negative log-likelihood for one path
@functools.partial(jax.jit, static_argnames=("J",))
def cir_nll(u: Array, x: Array, dt: Array, J: int = 128) -> Array:
    """
    x: (T,) path with NaNs allowed.
    dt: scalar or (T-1,) spacings.
    """
    k, th, s = pack_params(u)
    T = x.size

    # Masks for valid transitions (both endpoints finite)
    m = jnp.isfinite(x)
    mp = m[:-1] & m[1:]
    mp_f = mp.astype(x.dtype)

    # Broadcast dt and mask it (dummy value 1.0 where invalid; later zeroed by mp_f)
    dt_arr = dt if jnp.ndim(dt) else jnp.full(T - 1, dt, dtype=x.dtype)
    dt_eff = jnp.where(mp, dt_arr, 1.0)

    x_prev = jnp.where(mp, x[:-1], 1.0)
    x_next = jnp.where(mp, x[1:], 1.0)

    e = jnp.exp(-k * dt_eff)
    c = 2.0 * k / (s * s + 1e-30) / (1.0 - e)
    df = 4.0 * k * th / (s * s + 1e-30)
    lam = 2.0 * c * x_prev * e
    y = 2.0 * c * x_next

    logpdf = _logpdf_ncx2_poisson(y, df, lam, J=J) + jnp.log(2.0 * c)
    nll = -jnp.sum(mp_f * logpdf)
    return jnp.nan_to_num(nll, nan=1e30, posinf=1e30)

# -----------------------------------------------------------------------------
# Moment-based initializer (NaN-safe)
def cir_init_from_moments(x: Array, dt: Array) -> Array:
    mu = jnp.nanmean(x)
    var = jnp.nanvar(x)

    m = jnp.isfinite(x)
    mp = m[:-1] & m[1:]
    Tm = jnp.maximum(jnp.sum(mp), 1)
    cov = jnp.sum(jnp.where(mp, (x[:-1] - mu) * (x[1:] - mu), 0.0)) / Tm

    rho = jnp.clip(cov / jnp.maximum(var, 1e-12), 1e-3, 0.999)
    dt_mean = dt if jnp.ndim(dt) == 0 else jnp.maximum(jnp.nanmean(dt), 1e-6)
    k0 = -jnp.log(rho) / jnp.maximum(dt_mean, 1e-6)
    th0 = jnp.maximum(mu, 1e-6)
    s0 = jnp.sqrt(jnp.maximum(2.0 * k0 * jnp.maximum(var, 1e-12) / th0, 1e-12))

    a0 = inv_softplus(k0)
    b0 = inv_softplus(th0)
    sigma_rel = jnp.clip(s0 / jnp.sqrt(2.0 * k0 * th0), 1e-6, 0.99)
    c0 = logit(sigma_rel)
    return jnp.array([a0, b0, c0])

# -----------------------------------------------------------------------------
# Simple gradient descent (no Adam)
def gd_minimize(f, u0: Array, steps: int, lr: float, *f_args):
    val_and_grad = jax.jit(jax.value_and_grad(f))
    def body(i, state):
        u, _ = state
        val, g = val_and_grad(u, *f_args)
        g = jnp.where(jnp.isfinite(g), g, 0.0)
        u = u - lr * g
        return (u, val)
    uT, valT = lax.fori_loop(0, int(steps), body, (u0, jnp.inf))
    return uT, valT

# -----------------------------------------------------------------------------
# Fit one series
def fit_cir_one(x: Array, dt: Array, steps: int = 1200, lr: float = 2e-2, J: int = 128):
    u0 = cir_init_from_moments(x, dt)
    f = lambda u: cir_nll(u, x, dt, J=J)
    u_opt, _ = gd_minimize(f, u0, steps, lr)
    k, th, s = pack_params(u_opt)
    # first finite x0 (for your downstream GMM)
    x0 = x[jnp.argmax(jnp.isfinite(x).astype(jnp.int32))]
    return jnp.array([k, th, s]), x0

fit_cir_one_jit = jax.jit(fit_cir_one, static_argnames=("steps", "lr", "J"))

# -----------------------------------------------------------------------------
# Fit many series (batched vmap)
def fit_cir_many(X: Array,
                 dt: float,
                 steps: int = 1200,
                 lr: float = 2e-2,
                 J: int = 128,
                 batch_size: int = 2048) -> Dict[str, Array]:
    N, _ = X.shape
    ks, thetas, sigmas, x0s = [], [], [], []

    def fit_batch(Xb):
        params_x0 = jax.vmap(lambda x: fit_cir_one_jit(x, dt, steps=steps, lr=lr, J=J))(Xb)
        params = params_x0[0] # (B,3)
        x0 = params_x0[1] # (B,)
        return params, x0

    for start in range(0, N, batch_size):
        stop = min(N, start + batch_size)
        params, x0b = fit_batch(X[start:stop])
        ks.append(params[:, 0]); thetas.append(params[:, 1]); sigmas.append(params[:, 2]); x0s.append(x0b)

    return dict(
        kappa=jnp.concatenate(ks), theta=jnp.concatenate(thetas),
        sigma=jnp.concatenate(sigmas), x0=jnp.concatenate(x0s)
    )

# -----------------------------------------------------------------------------
# Optional: GMM in log space over (log κ, log θ, log σ, log x0)
def fit_joint_log_normal(params: Dict[str, Array],
                         n_components: int = 2,
                         *,
                         max_iter: int = 200,
                         tol: float = 1e-6,
                         reg_covar: float = 1e-6,
                         key: "jax.Array" = None) -> Dict[str, Array]:
    Z = jnp.stack([
        jnp.log(jnp.clip(params["kappa"], 1e-12, jnp.inf)),
        jnp.log(jnp.clip(params["theta"], 1e-12, jnp.inf)),
        jnp.log(jnp.clip(params["sigma"], 1e-12, jnp.inf)),
        jnp.log(jnp.clip(params["x0"], 1e-12, jnp.inf))
    ], axis=1) # (N,4)
    N, D = Z.shape
    K = int(jnp.clip(n_components, 1, max(1, N)))

    if K == 1:
        mean = jnp.mean(Z, axis=0)
        Zc = Z - mean
        cov = (Zc.T @ Zc) / jnp.maximum(N - 1, 1)
        return dict(weights=jnp.asarray([1.0]), means=mean[None, :], covs=cov[None, :, :])

    if key is None:
        key = jax.random.PRNGKey(0)

    # init
    idx = jax.random.choice(key, N, shape=(K,), replace=(K > N))
    means = Z[idx]
    Zc = Z - jnp.mean(Z, axis=0)
    base_cov = (Zc.T @ Zc) / jnp.maximum(N - 1, 1) + reg_covar * jnp.eye(D, dtype=Z.dtype)
    covs = jnp.tile(base_cov[None, :, :], (K, 1, 1))
    weights = jnp.ones((K,), dtype=Z.dtype) / K

    prev_ll = -jnp.inf
    for _ in range(max_iter):
        Ls = jnp.linalg.cholesky(covs + reg_covar * jnp.eye(D))
        mvn = distrax.MultivariateNormalTri(loc=means, scale_tri=Ls) # batch (K,), event (D,)
        log_joint = mvn.log_prob(Z[:, None, :]) + jnp.log(jnp.clip(weights, 1e-12, 1.0))
        log_sum = logsumexp(log_joint, axis=1)
        r = jnp.exp(log_joint - log_sum[:, None]) # (N,K)
        avg_ll = jnp.mean(log_sum)

        Nk = jnp.sum(r, axis=0)
        Nk_safe = jnp.maximum(Nk, 1e-8)
        weights = Nk_safe / jnp.sum(Nk_safe)
        means = (r.T @ Z) / Nk_safe[:, None]

        def cov_k(mu_k, nk_k, r_k):
            diff = Z - mu_k
            wdiff = diff * r_k[:, None]
            C = (wdiff.T @ diff) / nk_k + reg_covar * jnp.eye(D, dtype=Z.dtype)
            return C

        covs = jax.vmap(cov_k, in_axes=(0, 0, 1))(means, Nk_safe, r)
        if jnp.abs(avg_ll - prev_ll) < tol:
            break
        prev_ll = avg_ll

    return dict(weights=weights, means=means, covs=covs)

# -----------------------------------------------------------------------------
# Config
REAL_DATA_PATH = 'cds_public.csv'
MAX_DATAPOINTS_TO_FIT = -1 # set to -1 to fit all

# -----------------------------------------------------------------------------
def main():
    # Load data
    dt = 1.0
    df = pd.read_csv(REAL_DATA_PATH)
    df = df.set_index(df.columns[0])
    X = jnp.array(df.values)
    if MAX_DATAPOINTS_TO_FIT > 0:
        X = X[:MAX_DATAPOINTS_TO_FIT]
    X = X[:, 7:].reshape(X.shape[0]*20, X.shape[1]//20)  # make chunks of approximately quater of a year
    X = X[~jnp.isnan(X).any(axis=1)]
    print(np.sum(np.array(X) <= 0))

    # Fit
    fitted = fit_cir_many(X, dt=dt, steps=1000, lr=5e-4, J=128, batch_size=128)
    print(np.sum(~np.isfinite(np.array(fitted["kappa"]))))
    print(np.sum(~np.isfinite(np.array(fitted["theta"]))))
    print(np.sum(~np.isfinite(np.array(fitted["sigma"]))))
    print(np.sum(~np.isfinite(np.array(fitted["x0"]))))
    print(np.min(np.array(fitted["x0"])))
    joint = fit_joint_log_normal(fitted, n_components=3)

    print("\nFitted parameter medians:")
    print(f"kappa: {np.median(np.array(fitted['kappa'])):.6f}")
    print(f"theta: {np.median(np.array(fitted['theta'])):.6f}")
    print(f"sigma: {np.median(np.array(fitted['sigma'])):.6f}")
    print(f"x0 : {np.median(np.array(fitted['x0'])):.6f}")

    print("\nFitted joint (log-space) weights:")
    print(np.array2string(np.array(joint["weights"]), separator=",", max_line_width=np.inf))
    print("\nFitted joint (log-space) means:")
    print(np.array2string(np.array(joint["means"]), separator=",", max_line_width=np.inf))
    print("\nFitted joint (log-space) covariance:")
    print(np.array2string(np.array(joint["covs"]), separator=",", max_line_width=np.inf))

if __name__ == "__main__":
    main()
