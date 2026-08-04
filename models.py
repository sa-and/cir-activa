import jax
import jax.numpy as jnp
import distrax
import flax.linen as nn
from typing import Tuple, Optional, Any
from distributions import BucketedJointGaussianUniform, JointGaussianMixture




class SmallMLP(nn.Module):
    """
    A simple multi-layer perceptron with a single hidden layer.
    
    Attributes:
        out_features: Number of output features.
        hidden_dim: Number of hidden units in the hidden layer.
        comp_dtype: Data type for computations.
    """
    out_features: int
    hidden_dim: int = 128
    comp_dtype: jnp.dtype = jnp.float32
    use_bias: bool = True

    @nn.compact
    def __call__(self, x):
        x = nn.gelu(nn.Dense(self.hidden_dim, self.use_bias, dtype=self.comp_dtype,  param_dtype=jnp.float32)(x))
        x = nn.gelu(nn.Dense(self.hidden_dim, self.use_bias, dtype=self.comp_dtype,  param_dtype=jnp.float32)(x))
        out = nn.Dense(self.out_features, self.use_bias, dtype=self.comp_dtype, param_dtype=jnp.float32)(x)
        return out

class DependentDense(nn.Module):
    out_features: int
    comp_dtype: jnp.dtype = jnp.float32
    param_dtype: jnp.dtype = jnp.float32
    use_bias: bool = True
    hidden_dim: int = 128
    use_dependent: bool = True

    @nn.compact
    def __call__(self, x):
        if not self.use_dependent:
            return SmallMLP(
                out_features=self.out_features,
                hidden_dim=self.hidden_dim,
                use_bias=self.use_bias,
                comp_dtype=self.comp_dtype,
            )(x).astype(self.comp_dtype)

        data = SmallMLP(
            out_features=self.out_features,
            hidden_dim=self.hidden_dim,
            use_bias=self.use_bias,
            comp_dtype=self.comp_dtype,
            # param_dtype=self.param_dtype
        )(x[..., :-1, :])

        time = SmallMLP(
            out_features=self.out_features,
            hidden_dim=self.hidden_dim,
            use_bias=self.use_bias,
            comp_dtype=self.comp_dtype,
            # param_dtype=self.param_dtype
        )(x[..., -1:, :])

        # Concatenate results along the feature dimension
        return jnp.concatenate([data, time], axis=-2, dtype=self.comp_dtype)

class TransformerBlock(nn.Module):
    embedding_dim: int
    hidden_dim: int
    attention_heads: int
    dropout: float
    comp_dtype: jnp.dtype
    use_dependent_dense: bool = True

    @nn.compact
    def __call__(self, x, is_training: bool = True, mask: bool = None):
        # Layer normalization
        x_norm = nn.LayerNorm(reduction_axes=-1, dtype=self.comp_dtype)(x)

        # Multi-head self-attention
        attn_output = nn.MultiHeadDotProductAttention(
            out_features=x.shape[-1],
            num_heads=self.attention_heads,
            qkv_features=self.embedding_dim,
            dtype=self.comp_dtype,
            param_dtype=jnp.float32
        )(x_norm, mask=mask, deterministic=not is_training)

        # Residual connection with dropout
        x = x + nn.Dropout(rate=self.dropout, deterministic=not is_training)(attn_output)

        # Feed-forward network with layer norm
        x_ffn = nn.LayerNorm(reduction_axes=-1, dtype=self.comp_dtype)(x)
        x_ffn = DependentDense(out_features=x.shape[-1],
                               hidden_dim=self.hidden_dim, comp_dtype=self.comp_dtype,
                               use_dependent=self.use_dependent_dense,
                               )(x_ffn)

        # Second residual connection with dropout
        x = x + nn.Dropout(rate=self.dropout, deterministic=not is_training)(x_ffn)

        return x


class EquivariantNPTEncoder(nn.Module):
    """NPT-style encoder. Variable-equivariant everywhere except the initial
    input projection: when use_dependent_dense is set, the time variable gets
    its own input MLP (separate from the shared data-variable MLP) so the raw
    time channel can be downscaled to the data range before it enters the
    transformer. All cross-axis flips, attention, and the final head remain
    fully symmetric across variables.
    """
    hidden_dim: int
    attention_layers: int
    embedding_dim: int
    dropout: float
    attention_heads: int
    comp_dtype: jnp.dtype = jnp.float32
    use_dependent_dense: bool = False  # only the input projection splits data/time
    summary_dim: int = 1  # width of the final per-variable summary head

    def setup(self) -> None:
        assert self.attention_layers % 2 == 0, "Need an even number of attention layers"

    @nn.compact
    def __call__(self, x, is_training: bool):
        """
        :param: x: input dataset concatenated with intervention representation (batch_size, n_samples, n_vars, n_interventions+1)
        """
        # Initial per-position embedding. With use_dependent_dense, the time
        # variable (last position) gets its own input MLP, separate from the
        # shared data-variable MLP. This matters only here, at the raw-scale
        # entry point: the time channel lives at a very different scale (~150,
        # std ~29) than the data channels (~1), and a single shared projection
        # cannot downscale time without distorting the data variables — which
        # blows up the time latent dim and destabilizes the full-cov posterior.
        # Once time is downscaled here, all downstream NPT blocks and the final
        # head stay fully equivariant. The variable axis is at -2 at this point
        # (before any NPT axis-swap), so DependentDense splits data/time correctly.
        H = DependentDense(out_features=self.embedding_dim,
                           hidden_dim=self.hidden_dim,
                           comp_dtype=self.comp_dtype,
                           use_dependent=self.use_dependent_dense)(x)

        for _ in range(self.attention_layers):
            MHSA_H = TransformerBlock(
                embedding_dim=self.embedding_dim,
                hidden_dim=self.hidden_dim,
                attention_heads=self.attention_heads,
                dropout=self.dropout,
                comp_dtype=self.comp_dtype,
                use_dependent_dense=False,
            )(H, is_training=is_training)

            # flip N and d axes
            H = jnp.swapaxes(MHSA_H, -2, -3)

        z = nn.LayerNorm(reduction_axes=-1, dtype=self.comp_dtype)(H)
        z = jnp.mean(z, axis=-3)

        # Final per-position head — `summary_dim` channels per variable (shared
        # MLP over the variable axis, so the summary stays variable-equivariant).
        z = SmallMLP(out_features=self.summary_dim,
                     hidden_dim=self.hidden_dim,
                     comp_dtype=self.comp_dtype)(z)
        return z
    

class MVNDiagPerVarNetwork(nn.Module):
    """Equivariant diagonal-Gaussian head with `latent_per_var` (L) channels per
    variable. For each variable it emits L independent (mean, std) channels via a
    shared MLP over the variable axis, so permuting the variables permutes the
    output rows and there is no cross-variable or cross-channel coupling — the
    latent is block-diagonal across variables and diagonal within a variable.

    Input:  (..., n_vars, embed)
    Output: mean (..., n_vars, L), std (..., n_vars, L)
    """
    hidden_dim: int
    latent_per_var: int
    comp_dtype: jnp.dtype = jnp.float32
    # Smooth ceiling on the per-channel std:
    # bound to (std_floor, std_max) via a sigmoid. -1.0 = off (softplus).
    std_max: float = -1.0
    std_floor: float = 1e-2

    @nn.compact
    def __call__(self, x):
        x_f32 = x.astype(jnp.float32)
        L = self.latent_per_var
        mean = SmallMLP(out_features=L, hidden_dim=self.hidden_dim, comp_dtype=jnp.float32)(x_f32)
        std_raw = SmallMLP(out_features=L, hidden_dim=self.hidden_dim, comp_dtype=jnp.float32)(x_f32)
        if self.std_max > 0.0:
            std = self.std_floor + (self.std_max - self.std_floor) * nn.sigmoid(std_raw)
        else:
            std = nn.softplus(std_raw) + self.std_floor
        return mean, std


class GMMNetwork(nn.Module):
    """
    Network that outputs parameters for a Gaussian Mixture Model.

    Attributes:
        comp_dtype: Data type for computations.
        num_components: Number of mixture components.
        embedding_dim: Dimension of the embedding.
    """
    comp_dtype: jnp.dtype = jnp.bfloat16
    num_components: int = 1
    embedding_dim: int = 32
    use_dependent_dense: bool = True

    @nn.compact
    def __call__(self, x):
        x_f32 = x.astype(jnp.float32)

        # Compute per-component means and covariance factors per position
        means = DependentDense(out_features=self.num_components,
                         hidden_dim=self.embedding_dim,
                         comp_dtype=jnp.float32,
                         use_dependent=self.use_dependent_dense)(x_f32)  # Shape: (batch_size, data_dim, num_components)
        means = jnp.transpose(means, (0, 2, 1))  # Shape: (batch_size, num_components, data_dim)

        # Mixture weights (per sample, not per position)
        z_pooled = jnp.sum(x_f32, axis=1)  # Shape: (batch_size, embedding_dim)
        weights = SmallMLP(out_features=self.num_components,
                           hidden_dim=self.embedding_dim,
                           comp_dtype=jnp.float32)(z_pooled)  # Shape: (batch_size, num_components)
        weights = nn.softmax(weights)

        u = DependentDense(out_features=self.num_components * self.embedding_dim,
                     hidden_dim=self.embedding_dim,
                     comp_dtype=jnp.float32,
                     use_dependent=self.use_dependent_dense)(x_f32)

        u = u.reshape(*u.shape[:-1], self.num_components, self.embedding_dim)
        u = jnp.transpose(u, (0, 2, 1, 3))
        # full-covariance factor: uuᵀ + diag(softplus) for positive-definiteness
        covs = jnp.einsum("...id,...jd->...ij", u, u)
        vars = DependentDense(out_features=self.num_components, hidden_dim=self.embedding_dim, comp_dtype=jnp.float32,
                              use_dependent=self.use_dependent_dense)(x_f32)
        vars = jnp.transpose(vars, (0, 2, 1))
        vars = nn.softplus(vars) + 1e-2  # larger floor for stability
        eye = jnp.eye(vars.shape[-1])[None, None, :, :]
        vars = vars[..., None] * eye
        covs = covs + vars

        return weights, means, covs


class ConditionalDiagGMM(nn.Module):
    """Conditional diagonal GMM prior p(z | c) over the (V, L) latent.

    The non-expressive (ablation-1 OFF) prior. Fed from the obs context
    c = embedding_network(obs_input(dm, iv)) — the SAME obs-embedding the posterior's
    obs tower and the CNF prior use, so dm AND the intervention vector are folded in
    via the obs embedding network. There are NO pseudo-inputs and no gating tower.
    K mixture components; each component is a per-variable diagonal Gaussian over (V, L).

    Variable-equivariant by construction: the per-component means and log-stds come
    from a shared per-variable `DependentDense` head (so permuting variables permutes
    the V axis), while the mixture weights come from the V-pooled context (so they are
    permutation-invariant). Diagonal within (V, L): no cross-variable or cross-channel
    covariance, matching the diagonal posterior.
    """
    num_components: int
    latent_per_var: int
    embedding_dim: int = 32
    comp_dtype: jnp.dtype = jnp.float32
    use_dependent_dense: bool = True
    std_floor: float = 1e-2

    @nn.compact
    def __call__(self, c):
        """c: (B, V, E) obs+iv context. Returns weights (B,K), means (B,K,V,L),
        std (B,K,V,L)."""
        c = c.astype(jnp.float32)
        B, V = c.shape[0], c.shape[1]
        K, L = self.num_components, self.latent_per_var

        means = DependentDense(out_features=K * L, hidden_dim=self.embedding_dim,
                               comp_dtype=jnp.float32,
                               use_dependent=self.use_dependent_dense)(c)  # (B,V,K*L)
        means = means.reshape(B, V, K, L).transpose(0, 2, 1, 3)            # (B,K,V,L)

        log_std = DependentDense(out_features=K * L, hidden_dim=self.embedding_dim,
                                 comp_dtype=jnp.float32,
                                 use_dependent=self.use_dependent_dense)(c)
        log_std = log_std.reshape(B, V, K, L).transpose(0, 2, 1, 3)         # (B,K,V,L)
        std = nn.softplus(log_std) + self.std_floor

        pooled = jnp.sum(c, axis=1)                                         # (B,E)
        weights = SmallMLP(out_features=K, hidden_dim=self.embedding_dim,
                           comp_dtype=jnp.float32)(pooled)
        weights = nn.softmax(weights)                                      # (B,K)
        return weights, means, std

    @staticmethod
    def distribution(weights, means, std) -> distrax.Distribution:
        """Mixture over K per-variable diagonal Gaussians: batch (B,), event (V,L)."""
        comp = distrax.Independent(
            distrax.Normal(loc=means.astype(jnp.float32), scale=std.astype(jnp.float32)),
            reinterpreted_batch_ndims=2)
        return distrax.MixtureSameFamily(
            distrax.Categorical(probs=weights.astype(jnp.float32)), comp)


class BucketNetwork(nn.Module):
    """Decoder head for the bucketed-joint design.

    Per latent z, emits K bucket parameter sets:
        means:    (B, K, N_data)             — bucket-conditional data means
        cov_tril: (B, K, N_data, N_data)     — lower-triangular Cholesky factor
        A:        (B, K, N_data)             — linear coupling to time

    Variable-equivariant: each per-data-position MLP is shared across the
    data axis, so permuting the data variables in the input permutes the
    output dimensions correspondingly. The covariance is parameterized as
    Σ = u·uᵀ + diag(softplus(v) + floor) (an equivariant construction), with
    Cholesky taken internally to expose `cov_tril` to the distribution.

    Input x has shape (B, n_vars, E). The time slot (position -1) is dropped
    here because the bucket parameters are only over data variables — the
    time marginal is a fixed Uniform handled at the distribution level.
    """
    comp_dtype: jnp.dtype = jnp.float32
    num_buckets: int = 1
    embedding_dim: int = 32

    @nn.compact
    def __call__(self, x):
        x_f32 = x.astype(jnp.float32)
        x_data = x_f32[..., :-1, :]                                 # (B, n_data, E)
        K = self.num_buckets
        rank = self.embedding_dim
        n_data = x_data.shape[-2]

        # Means: per-data-variable MLP, K scalars per variable.
        means = SmallMLP(out_features=K,
                         hidden_dim=self.embedding_dim,
                         comp_dtype=jnp.float32)(x_data)            # (B, n_data, K)
        means = jnp.swapaxes(means, -1, -2)                         # (B, K, n_data)

        # Coupling A: same per-variable structure as means.
        A = SmallMLP(out_features=K,
                     hidden_dim=self.embedding_dim,
                     comp_dtype=jnp.float32)(x_data)                # (B, n_data, K)
        A = jnp.swapaxes(A, -1, -2)                                 # (B, K, n_data)

        # Equivariant covariance: u·uᵀ + diag(softplus(v) + floor).
        u = SmallMLP(out_features=K * rank,
                     hidden_dim=self.embedding_dim,
                     comp_dtype=jnp.float32)(x_data)                # (B, n_data, K*rank)
        u = u.reshape(u.shape[:-1] + (K, rank))                     # (B, n_data, K, rank)
        u = jnp.transpose(u, (0, 2, 1, 3))                          # (B, K, n_data, rank)

        v = SmallMLP(out_features=K,
                     hidden_dim=self.embedding_dim,
                     comp_dtype=jnp.float32)(x_data)                # (B, n_data, K)
        v = jnp.swapaxes(v, -1, -2)                                 # (B, K, n_data)

        cov = jnp.einsum("...id,...jd->...ij", u, u)                # (B, K, n_data, n_data)
        diag_floor = jax.nn.softplus(v) + 1e-3                      # (B, K, n_data)
        cov = cov + diag_floor[..., None] * jnp.eye(n_data)
        cov_tril = jnp.linalg.cholesky(cov)                         # (B, K, n_data, n_data)
        return means, cov_tril, A


class SimpleTransformerDecoder(nn.Module):
    data_dim: int
    num_components: int
    hidden_dim: int
    attention_layers: int
    dropout: float
    embedding_dim: int
    attention_heads: int
    comp_dtype: jnp.dtype = jnp.float32
    use_dependent_dense: bool = True

    @nn.compact
    def __call__(self, decoder_input, is_training: bool = True):
        # determine means and weights with interventional blocks
        z = DependentDense(self.embedding_dim, hidden_dim=self.hidden_dim, comp_dtype=self.comp_dtype,
                           use_dependent=self.use_dependent_dense)(decoder_input)

        # z = TransformerBlock(embedding_dim=self.embedding_dim,
        #                 hidden_dim=self.hidden_dim,
        #                 attention_heads=self.attention_heads,
        #                 dropout=self.dropout,
        #                 comp_dtype=self.comp_dtype)(z, is_training=is_training)

        # Transformer layers without positional embeddings
        for _ in range(self.attention_layers):
            z = TransformerBlock(
                embedding_dim=self.embedding_dim,
                hidden_dim=self.hidden_dim,
                attention_heads=self.attention_heads,
                dropout=self.dropout,
                comp_dtype=self.comp_dtype
            )(z, is_training=is_training)

        z = nn.LayerNorm(reduction_axes=-1)(z)


        weights, means, covs = GMMNetwork(
                                        num_components=self.num_components,
                                          embedding_dim=self.embedding_dim,
                                          comp_dtype=self.comp_dtype,
                                          use_dependent_dense=self.use_dependent_dense,
                                        )(z)
        return weights, means, covs


class SimpleTransformerBucketDecoder(nn.Module):
    """Decoder variant that emits bucket parameters instead of a per-z GMM.

    Per latent z, returns (means, cov_tril, A) for K time buckets — the time
    marginal is a fixed Uniform handled at the distribution level, not here.
    """
    data_dim: int
    num_buckets: int
    hidden_dim: int
    attention_layers: int
    dropout: float
    embedding_dim: int
    attention_heads: int
    comp_dtype: jnp.dtype = jnp.float32
    use_dependent_dense: bool = True

    @nn.compact
    def __call__(self, decoder_input, is_training: bool = True):
        z = DependentDense(self.embedding_dim, hidden_dim=self.hidden_dim, comp_dtype=self.comp_dtype,
                           use_dependent=self.use_dependent_dense)(decoder_input)

        for _ in range(self.attention_layers):
            z = TransformerBlock(
                embedding_dim=self.embedding_dim,
                hidden_dim=self.hidden_dim,
                attention_heads=self.attention_heads,
                dropout=self.dropout,
                comp_dtype=self.comp_dtype
            )(z, is_training=is_training)

        z = nn.LayerNorm(reduction_axes=-1)(z)

        means, cov_tril, A = BucketNetwork(
            num_buckets=self.num_buckets,
            embedding_dim=self.embedding_dim,
            comp_dtype=self.comp_dtype,
        )(z)
        return means, cov_tril, A

class EquivariantVelocityField(nn.Module):
    """Permutation-equivariant velocity field v_theta(z, c, tau) for the CNF prior.

    Operates on per-variable tokens: token v carries [z_v, c_v, tau, is_time]. All
    ops are token-wise weight-tied maps + self-attention with NO positional encoding,
    so the field is equivariant under permutations of the variable axis. The only
    symmetry break is a learned additive `time_embed` applied to the time token
    (last index) — exactly where the rest of the model distinguishes time.

    Inputs:  z (B, V, L), c (B, V, E), tau scalar, is_time (V,)
    Output:  dz/dtau (B, V, L)
    """
    embedding_dim: int
    hidden_dim: int
    attention_heads: int
    attention_layers: int = 2
    comp_dtype: jnp.dtype = jnp.float32
    # Smooth ceiling on the per-variable velocity magnitude. If > 0, the field
    # output is bounded to (-velocity_max, velocity_max) via v_max·tanh(v/v_max)
    # (≈ identity near 0, saturating at ±v_max). Because the CNF integrates
    # dz/dtau over tau∈[0,1], a bound B on |v| bounds the per-dim displacement by
    # ~B, so the prior std cannot run away (an observed flow blow-up: time-dim
    # prior std -> 1267). This is the prior-side analogue of `posterior_std_max`,
    # which caps the encoder posterior scale. -1.0 = off (unbounded velocity).
    velocity_max: float = -1.0

    @nn.compact
    def __call__(self, z, c, tau, is_time):
        z = z.astype(jnp.float32)
        c = c.astype(jnp.float32)
        B, V, L = z.shape[0], z.shape[-2], z.shape[-1]
        tau_ch = jnp.broadcast_to(jnp.asarray(tau, jnp.float32), (B, V, 1))
        it_ch = jnp.broadcast_to(is_time.astype(jnp.float32)[None, :, None], (B, V, 1))

        feat = jnp.concatenate([z, c, tau_ch, it_ch], axis=-1)  # (B, V, L+E+2)
        h = nn.Dense(self.embedding_dim, dtype=jnp.float32, param_dtype=jnp.float32)(feat)

        # Learned time-type embedding: added only to the time token. Broadcast
        # (B,V,1) * (E,) -> (B,V,E); zero on every data token, so equivariance over
        # the data variables is preserved.
        time_embed = self.param('time_embed', nn.initializers.normal(stddev=0.1),
                                (self.embedding_dim,), jnp.float32)
        h = h + it_ch * time_embed

        for _ in range(self.attention_layers):
            h = TransformerBlock(
                embedding_dim=self.embedding_dim,
                hidden_dim=self.hidden_dim,
                attention_heads=self.attention_heads,
                dropout=0.0,
                comp_dtype=jnp.float32,
                use_dependent_dense=False,
            )(h, is_training=False)

        v = SmallMLP(out_features=L, hidden_dim=self.hidden_dim,
                     comp_dtype=jnp.float32)(h)  # (B, V, L)
        if self.velocity_max > 0.0:
            # Smooth, ~identity-near-0 ceiling bounding the integrated displacement.
            v = self.velocity_max * jnp.tanh(v / self.velocity_max)
        return v


class ConditionalCNF(nn.Module):
    """Conditional continuous normalizing flow prior p(z | c).

    Wraps a single permutation-equivariant velocity field, integrated with a
    dependency-free fixed-step RK4 scheme (unrolled Python loop, differentiable by
    backprop-through-solver). Base distribution is standard N(0, I) over the
    (V, L) latent, which is exchangeable over variables and therefore preserves
    variable equivariance.

    Generative direction F: u (tau=0) -> z (tau=1) via dz/dtau = v(z, tau, c).
    Change of variables: log p(z) = log N(u;0,I) - integral_0^1 tr(dv/dz) dtau.
    """
    embedding_dim: int
    hidden_dim: int
    attention_heads: int
    attention_layers: int = 2
    n_ode_steps: int = 8
    velocity_max: float = -1.0  # smooth ceiling on |v|; bounds prior scale. -1 = off.

    def setup(self):
        self.vf = EquivariantVelocityField(
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            attention_heads=self.attention_heads,
            attention_layers=self.attention_layers,
            velocity_max=self.velocity_max,
        )

    def _is_time(self, V):
        # Time is the last variable index.
        return jax.nn.one_hot(V - 1, V, dtype=jnp.float32)

    def _vf_params(self, z, c, is_time, tau0):
        """Create the velocity-field params (direct bound call) and return them, so
        the field can be called *functionally* inside lax.scan / vmap / jvp.

        The integration loops below use lax.scan rather than Python unrolling: the
        velocity field is compiled once instead of n_ode_steps times, which keeps
        XLA compilation time bounded (the unrolled version is pathologically slow
        to compile under distributed sharding). Gradients w.r.t. these params flow
        normally — they are the same traced leaves bound to the parent's params.
        """
        _ = self.vf(z, c, tau0, is_time)
        return self.vf.variables['params']

    @staticmethod
    def _base_log_prob(u):
        # Event is the full (V, L) latent: standard N(0, I) over V*L dims.
        D = u.shape[-1] * u.shape[-2]
        return -0.5 * (D * jnp.log(2.0 * jnp.pi) + jnp.sum(u ** 2, axis=(-1, -2)))

    def forward(self, u, c):
        """Sample path: integrate dz/dtau = v from tau=0 (u) to tau=1 (z)."""
        u = u.astype(jnp.float32)
        is_time = self._is_time(u.shape[-2])
        vf_params = self._vf_params(u, c, is_time, 0.0)
        h = 1.0 / self.n_ode_steps

        def vel(z, tau):
            return self.vf.apply({'params': vf_params}, z, c, tau, is_time)

        def body(z, tau):
            k1 = vel(z, tau)
            k2 = vel(z + 0.5 * h * k1, tau + 0.5 * h)
            k3 = vel(z + 0.5 * h * k2, tau + 0.5 * h)
            k4 = vel(z + h * k3, tau + h)
            return z + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), None

        taus = jnp.arange(self.n_ode_steps, dtype=jnp.float32) * h  # 0, h, ..., (n-1)h
        z, _ = jax.lax.scan(body, u, taus)
        return z

    def log_prob(self, z, c):
        """log p(z | c): integrate backward tau=1 -> 0 with lax.scan, accumulating
        the exact Jacobian trace (vmapped over the V basis tangents).

        With da/dtau = tr and backward integration over [1, 0],
        a_final = integral_1^0 tr dtau = -integral_0^1 tr dtau, so
        log p(z) = log N(u;0,I) + a_final.
        """
        z = z.astype(jnp.float32)
        V, L = z.shape[-2], z.shape[-1]
        D = V * L
        is_time = self._is_time(V)
        vf_params = self._vf_params(z, c, is_time, 1.0)
        h = 1.0 / self.n_ode_steps
        # Tangent basis over the full (V, L) event: one-hot per flattened event dim.
        basis = jnp.eye(D, dtype=jnp.float32).reshape(D, V, L)

        def vel(zz, tau):
            return self.vf.apply({'params': vf_params}, zz, c, tau, is_time)

        def dyn(zz, tau):
            vfun = lambda z_: vel(z_, tau)
            v0 = vfun(zz)
            # Exact trace: col(e_k) = J @ e_k (k-th column of the Jacobian over the
            # flattened (V, L) event); trace = sum_k col(e_k)[..., k]. vmap keeps
            # this one vectorized velocity-field evaluation instead of D unrolled.
            def col(e):
                _, Jv = jax.jvp(vfun, (zz,), (jnp.broadcast_to(e, zz.shape),))
                return Jv                          # (..., V, L)
            J_cols = jax.vmap(col)(basis)          # (D, ..., V, L)
            J_flat = J_cols.reshape((D,) + zz.shape[:-2] + (D,))  # (D, ..., D)
            tr = jnp.einsum('i...i->...', J_flat)  # (...,)
            return v0, tr

        def body(carry, tau):
            zz, a = carry
            v1, t1 = dyn(zz, tau)
            v2, t2 = dyn(zz - 0.5 * h * v1, tau - 0.5 * h)
            v3, t3 = dyn(zz - 0.5 * h * v2, tau - 0.5 * h)
            v4, t4 = dyn(zz - h * v3, tau - h)
            zz = zz - (h / 6.0) * (v1 + 2 * v2 + 2 * v3 + v4)
            a = a - (h / 6.0) * (t1 + 2 * t2 + 2 * t3 + t4)
            return (zz, a), None

        taus = 1.0 - jnp.arange(self.n_ode_steps, dtype=jnp.float32) * h  # 1, 1-h, ...
        (z0, a), _ = jax.lax.scan(body, (z, jnp.zeros(z.shape[:-2], jnp.float32)), taus)
        return self._base_log_prob(z0) + a

    def __call__(self, z, c):
        # Default entry point (used for initialization).
        return self.log_prob(z, c)


class SimpleCVAE(nn.Module):
    """CIR-ACTIVA: amortized interventional forecaster for multivariate CIR series.

    A conditional VAE over the interventional trajectory. Time is promoted to a
    variable, so a "task" is (observational context dm, intervention vector iv)
    -> a distribution over (data, time) points of the interventional process.

      encoder   two EquivariantNPTEncoder towers (obs path + interventional
                path), mean-pooled over samples, into a diagonal Gaussian
                posterior over a (V, L) latent -- L channels per variable.
      prior     conditional CNF over the same (V, L) latent, conditioned on the
                obs+intervention context (`use_flow_prior=True`), or a
                conditional diagonal GMM as the weaker ablation baseline.
      decoder   bucketed joint over (X, t) partitioned into K horizon buckets
                (`use_bucket_decoder=True`), or a plain GMM over (X, t).

    Both switches are the two axes of the ablation study; the two `False`
    settings together give the "base" model. Everything is permutation-
    equivariant over variables and invariant over context samples.
    """
    data_dim: int
    hidden_dim: int
    embedding_dim: int
    dropout: float
    attention_heads: int
    encoder_attention_layers: int
    decoder_attention_layers: int
    decoder_mixture_components: int
    comp_dtype: jnp.dtype = jnp.float32
    prior_mixture_components: int = 2
    use_dependent_dense: bool = True
    # Smooth ceiling on the posterior std (q head only). -1.0 = off. Anchors the
    # latent scale when the prior is a learned flow (see MVNDiagPerVarNetwork).
    posterior_std_max: float = -1.0
    # ---- Per-variable latent capacity. The latent z is (B, V, latent_per_var):
    # an L-dim vector per variable instead of a single scalar, so the decoder
    # receives enough information per variable to express a t-shape (not just a
    # level). The posterior/prior are diagonal Gaussians over (V, L): block-
    # diagonal across variables AND diagonal within variable — equivariant over
    # variables (shared per-variable head), invariant over samples (encoder mean-
    # pools over S). `latent_per_var` is the SINGLE expressiveness knob: it also
    # sets the encoder's per-variable summary width (via `_summary_dim()` below),
    # so the upstream deterministic feature and the latent bottleneck always match
    # (no starving an L-wide latent with a narrow summary, no wasting a wide summary
    # on a scalar latent). With expressive_model=False this drops to 1 everywhere.
    latent_per_var: int = 8
    # ---- Prior family switch (ABLATION 1 "expressiveness"). True (default) = the
    # conditional CNF prior p(z|c): a permutation-equivariant continuous normalizing
    # flow conditioned on the obs context. False = a conditional diagonal GMM prior
    # (ConditionalDiagGMM) fed from the SAME obs+iv embedding — the weaker non-flow
    # baseline. Together with `latent_per_var` (8 vs 1) and the flow-only stabilizers
    # this toggles the whole "expressive latent" block. (The gated-VAMP pseudo-input
    # prior was removed; this GMM baseline has no pseudo-inputs and no gating.)
    use_flow_prior: bool = True
    flow_attention_layers: int = 2
    n_ode_steps: int = 8
    flow_velocity_max: float = -1.0  # CNF velocity ceiling; bounds prior scale. -1 = off.
    # ---- Decoder family switch. False (default) = per-z GMM over (X, t)
    # (SimpleTransformerDecoder + MixtureSameFamily of MVNFullCov). True = bucketed
    # joint (SimpleTransformerBucketDecoder + BucketedJointGaussianUniform): the
    # `decoder_mixture_components` mixture components become that many equal-width
    # time buckets over [bucket_t_min, bucket_t_max] — the mixture factorizes over
    # time (hard routing k(t)), and within each bucket the data conditional is
    # coupled to t via a linear-in-t shift. So the time-conditional moments vary by
    # construction (sidesteps the GMM time-mean collapse). Only the decoder/
    # likelihood family changes — encoder, posterior and prior are identical, so
    # the ELBO objective is unchanged.
    use_bucket_decoder: bool = False
    # ---- Data-space transform, shared by BOTH decoders (backbone). "sqrt" models
    # Y=sqrt(X) as Gaussian (CIR positivity) with the change-of-variables Jacobian;
    # "identity" = raw Gaussian. Applied to the DATA dims only (time untouched) and
    # encapsulated inside the decoder distribution (BucketedJointGaussianUniform /
    # JointGaussianMixture), so the same mechanism drives both decoder families.
    data_transform: str = "sqrt"  # "sqrt" (CIR positivity) or "identity"
    bucket_t_min: float = 200.0  # raw-time support lower bound (set from data in train.py)
    bucket_t_max: float = 300.0  # raw-time support upper bound (set from data in train.py)

    def _summary_dim(self) -> int:
        # Tie the encoder's per-variable summary width to the latent width — one
        # expressiveness knob drives both (see latent_per_var).
        return self.latent_per_var

    def setup(self):
        self.data_scale = self.param(
            'data_scale',
            nn.initializers.constant(1.0),
            (1,)
        )
        self.time_scale = self.param(
            'time_scale',
            nn.initializers.constant(300.0),
            (1,)
        )
        # Two-tower encoder: obs path uses embedding_network;
        # the interventional path gets its own independent
        # EquivariantNPTEncoder with identical hyperparameters.
        self.embedding_network = EquivariantNPTEncoder(
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            attention_heads=self.attention_heads,
            attention_layers=self.encoder_attention_layers,
            comp_dtype=self.comp_dtype,
            use_dependent_dense=self.use_dependent_dense,
            summary_dim=self._summary_dim(),
        )
        self.q_conditioner = TransformerBlock(
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            attention_heads=self.attention_heads,
            dropout=self.dropout,
            comp_dtype=self.comp_dtype,
        )
        self.embedding_network_int = EquivariantNPTEncoder(
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            attention_heads=self.attention_heads,
            attention_layers=self.encoder_attention_layers,
            comp_dtype=self.comp_dtype,
            use_dependent_dense=self.use_dependent_dense,
            summary_dim=self._summary_dim(),
        )
        if self.use_bucket_decoder:
            self.decoder_network = SimpleTransformerBucketDecoder(
                data_dim=self.data_dim,
                embedding_dim=self.embedding_dim,
                hidden_dim=self.hidden_dim,
                dropout=self.dropout,
                attention_heads=self.attention_heads,
                attention_layers=self.decoder_attention_layers,
                num_buckets=self.decoder_mixture_components,  # K components -> K time buckets
                comp_dtype=self.comp_dtype,
                use_dependent_dense=self.use_dependent_dense,
                name='simple_decoder',
            )
        else:
            self.decoder_network = SimpleTransformerDecoder(
                data_dim=self.data_dim,
                embedding_dim=self.embedding_dim,
                hidden_dim=self.hidden_dim,
                dropout=self.dropout,
                attention_heads=self.attention_heads,
                attention_layers=self.decoder_attention_layers,
                num_components=self.decoder_mixture_components,
                comp_dtype=self.comp_dtype,
                use_dependent_dense=self.use_dependent_dense,
                name='simple_decoder',
            )
        # ---- Prior over the (V, L) latent (ABLATION 1). Both families consume the
        # same obs+iv context c = _prior_context(dm, iv). The posterior head is
        # selected independently below.
        if self.use_flow_prior:
            self.flow_prior = ConditionalCNF(
                embedding_dim=self.embedding_dim,
                hidden_dim=self.hidden_dim,
                attention_heads=self.attention_heads,
                attention_layers=self.flow_attention_layers,
                n_ode_steps=self.n_ode_steps,
                velocity_max=self.flow_velocity_max,
            )
        else:
            self.gmm_prior = ConditionalDiagGMM(
                num_components=self.prior_mixture_components,
                latent_per_var=self.latent_per_var,
                embedding_dim=self.embedding_dim,
                comp_dtype=self.comp_dtype,
                use_dependent_dense=self.use_dependent_dense,
            )

        # ---- Posterior head: diagonal Gaussian over (V, L). Replaces the parent's
        # full-cov q head (which is left assigned-but-unused for SimpleCVAE).
        self.q_diag_head = MVNDiagPerVarNetwork(
            hidden_dim=self.hidden_dim,
            latent_per_var=self.latent_per_var,
            comp_dtype=jnp.float32,
            std_max=self.posterior_std_max,
        )

    def __call__(self, x: jnp.ndarray, dm: jnp.ndarray,
                intervention_vector: jnp.ndarray, is_training: bool, rng) \
                -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Uses the modified encoder which appends the intervention vector to the input, performs reparameterization,
        and decodes to give the conditional output distribution parameters.
        """
        z_mean_hat, z_cov = self.encode(x, dm, intervention_vector, is_training)
        z_reparam = self.reparameterize(z_mean_hat, z_cov, rng)
        weights, means, covs = self.decode(z_reparam, is_training)
        return weights, means, covs, z_mean_hat, z_cov, z_reparam

    def get_bucketed_distr(self, means: jnp.ndarray, cov_tril: jnp.ndarray,
                           A: jnp.ndarray) -> distrax.Distribution:
        """Build a BucketedJointGaussianUniform over (X, t) from raw-space bucket
        params. Leading batch dims of means/cov_tril/A are preserved; event is
        (n_data + 1) with the time marginal a fixed Uniform[t_min, t_max]."""
        return BucketedJointGaussianUniform(
            means.astype(jnp.float32), cov_tril.astype(jnp.float32), A.astype(jnp.float32),
            self.bucket_t_min, self.bucket_t_max, transform=self.data_transform)

    def get_decoded_distr(self, weights: jnp.ndarray, means: jnp.ndarray,
                          covs: jnp.ndarray) -> distrax.Distribution:
        """Override the parent's plain GMM mixture with the transform-aware
        `JointGaussianMixture`, so the per-z GMM decoder encapsulates the data
        transform (sqrt/identity) the same way the bucket decoder does. `means`/
        `covs` are raw-unit joint (X, t) params; n_data = event - 1 (time last)."""
        n_data = means.shape[-1] - 1
        return JointGaussianMixture(
            weights, means, covs, n_data=n_data, transform=self.data_transform)

    def inference(self, dm: jnp.array, intervention_vector: jnp.array, rng, samples_from_prior: int=2):
        rng, samplekey = jax.random.split(rng)
        prior_distribution = None
        prior_samples = self.prior_sample(dm=dm, intervention_vector=intervention_vector,
                                          rng=samplekey, n=samples_from_prior, is_training=False)

        dec_a, dec_b, dec_c = jax.vmap(lambda z: self.decode(z, is_training=False))(prior_samples)

        b = prior_samples.shape[1]
        s = prior_samples.shape[0]
        if self.use_bucket_decoder:
            # dec_a/b/c = (means, cov_tril, A), each (S, B, K, n_data). Move S next to
            # B so the outer uniform Categorical mixes over the S prior samples.
            inner = self.get_bucketed_distr(
                dec_a.swapaxes(0, 1), dec_b.swapaxes(0, 1), dec_c.swapaxes(0, 1))
            decod_distribution = distrax.MixtureSameFamily(
                distrax.Categorical(probs=jnp.ones((b, s)) / s),
                inner,
            )
            return decod_distribution, prior_distribution

        # GMM decoder: flatten the (S prior-sample × K component) mixture into a
        # single K'=S*K mixture with weights (1/S)·w_k, then wrap in the transform-
        # aware JointGaussianMixture (handles sqrt/identity, X-space sample/log_prob).
        w = (dec_a.swapaxes(0, 1) / s).reshape(b, -1)                       # (B, S*K)
        m = dec_b.swapaxes(0, 1)                                            # (B, S, K, n)
        m = m.reshape(b, -1, m.shape[-1])                                  # (B, S*K, n)
        c = dec_c.swapaxes(0, 1)                                            # (B, S, K, n, n)
        c = c.reshape(b, -1, c.shape[-2], c.shape[-1])                     # (B, S*K, n, n)
        decod_distribution = self.get_decoded_distr(weights=w, means=m, covs=c)
        return decod_distribution, prior_distribution
        

    def init_networks(self, x, dm, intervention_vector, is_training, rng):
        """Special method to ensure all networks are initialized"""
        # Call the regular forward pass
        outputs = self(x, dm, intervention_vector, is_training, rng)

        # Also call the prior to make sure it's initialized
        z_dummy = jnp.zeros((dm.shape[0], dm.shape[2], self.latent_per_var), dtype=jnp.float32)
        _ = self.prior_log_prob(z_dummy, dm, intervention_vector, is_training)
        _ = self.prior_sample(dm, intervention_vector, rng, n=1, is_training=is_training)

        return outputs

    def _prior_context(self, dm: jnp.ndarray, intervention_vector: jnp.ndarray,
                       is_training: bool = False) -> jnp.ndarray:
        """Per-variable, sample-invariant obs context c (B, V, E) for the flow prior.

        Reuses the obs-path embedding network: the EquivariantNPTEncoder
        mean-pools over the sample axis (S), so c is invariant to permutations
        of the observations and equivariant under permutations of the
        variables. Both prior families (flow and GMM) consume the same c.
        """
        dm, _ = self.process_input_for_encoding(dm, dm)
        return self.embedding_network(self._make_obs_input(dm, intervention_vector), is_training)

    def prior_log_prob(self, z: jnp.ndarray, dm: jnp.ndarray,
                       intervention_vector: jnp.ndarray, is_training: bool = True) -> jnp.ndarray:
        """log p(z | dm, iv) under the conditional prior. Returns (B,)."""
        c = self._prior_context(dm, intervention_vector, is_training)
        if self.use_flow_prior:
            return self.flow_prior.log_prob(z.astype(jnp.float32), c)
        weights, means, std = self.gmm_prior(c)
        return ConditionalDiagGMM.distribution(weights, means, std).log_prob(z.astype(jnp.float32))

    def prior_sample(self, dm: jnp.ndarray, intervention_vector: jnp.ndarray,
                     rng, n: int = 1, is_training: bool = False) -> jnp.ndarray:
        """Draw n samples from the prior per batch element. Returns (n, B, V, L)."""
        c = self._prior_context(dm, intervention_vector, is_training)
        B, V = c.shape[0], c.shape[-2]
        if self.use_flow_prior:
            u = jax.random.normal(rng, (n, B, V, self.latent_per_var), dtype=jnp.float32)
            return jax.vmap(lambda u_i: self.flow_prior.forward(u_i, c))(u)
        weights, means, std = self.gmm_prior(c)
        return ConditionalDiagGMM.distribution(weights, means, std).sample(
            seed=rng, sample_shape=(n,))  # (n, B, V, L)

    def process_input_for_encoding(self, x: jnp.ndarray, dm: jnp.ndarray) -> jnp.ndarray:
        return x, dm

    def _make_obs_input(self, dm: jnp.ndarray, intervention_vector: jnp.ndarray) -> jnp.ndarray:
        """Obs path: [data, broadcast intervention value] → (..., S, V, 2).

        Mirrors the int path so the observational encoder also sees which
        variable is intervened (ACTIVA-style two-tower conditioning)."""
        int_vals = intervention_vector[..., jnp.newaxis, :]   # (..., 1, V)
        int_vals = jnp.broadcast_to(int_vals, dm.shape)        # (..., S, V)
        return jnp.concatenate([dm[..., jnp.newaxis],
                                 int_vals[..., jnp.newaxis]], axis=-1)

    def _make_int_input(self, x: jnp.ndarray, intervention_vector: jnp.ndarray) -> jnp.ndarray:
        """Int path: [data, masked intervention value] → (..., S, V, 2).
        intervention_vector shape must broadcast with x over all but the last dim."""
        int_vals = intervention_vector[..., jnp.newaxis, :]  # (..., 1, V)
        int_vals = jnp.broadcast_to(int_vals, x.shape)        # (..., S, V)
        return jnp.concatenate([x[..., jnp.newaxis],
                                 int_vals[..., jnp.newaxis]], axis=-1)

    def encode(self, x: jnp.ndarray, dm: jnp.ndarray, intervention_vector: jnp.ndarray, is_training: bool):
        """
        Overrides the parent's encode to accept the intervention_vector.
        """
        x, dm = self.process_input_for_encoding(x, dm)
        z_obs = self.embedding_network(self._make_obs_input(dm, intervention_vector), is_training)
        z_int = self.embedding_network_int(self._make_int_input(x, intervention_vector), is_training)

        # Intervention info is now carried by the embeddings — no explicit iv in q_conditioner
        conditioned_means = jnp.concatenate([z_obs, z_int], axis=-1)
        out = self.q_conditioner(conditioned_means, is_training=is_training)
        # Diagonal (V, L) posterior: mean/std are (B, V, L). The second return
        # carries the per-channel std (not a full covariance) — get_encoded_
        # distribution / reparameterize below interpret it as such.
        mean, std = self.q_diag_head(out)
        return mean, std

    def reparameterize(self, z_mean: jnp.ndarray, z_std: jnp.ndarray, rng: jax.random.PRNGKey) -> jnp.ndarray:
        """Diagonal reparameterization for the (V, L) latent: z = mean + std·eps.

        Overrides the parent's full-cov (Cholesky) reparameterization. `z_std` is
        the per-(variable, channel) standard deviation, same shape as `z_mean`
        (B, V, L)."""
        rng, samplekey = jax.random.split(rng)
        eps = jax.random.normal(samplekey, shape=z_mean.shape)
        z = z_mean + z_std.astype(jnp.float32) * eps
        return z.astype(self.comp_dtype)

    def get_encoded_distribution(self, mean, cov) -> distrax.Distribution:
        """Diagonal (V, L) posterior q(z|x). The `cov` argument carries the per-
        (variable, channel) std (kept name for the train.py call site). Wrapping
        with Independent over the last two axes makes the event (V, L), so
        log_prob sums over both variables and channels -> (B,)."""
        return distrax.Independent(
            distrax.Normal(loc=mean.astype(jnp.float32), scale=cov.astype(jnp.float32)),
            reinterpreted_batch_ndims=2,
        )

    def decode(self, z: jnp.ndarray, is_training: bool) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Decode z to decoder parameters (raw data/time units).

        GMM family   -> (weights, means, covs)        scaled by data/time_scale.
        Bucket family -> (means, cov_tril, A) over data dims only; the time
            marginal is a fixed Uniform[bucket_t_min, bucket_t_max] handled by the
            distribution. Means/Cholesky scale by data_scale (raw data units); the
            in-bucket coupling A scales by data_scale/time_scale so A·(t - c_k)
            (raw time) lands in raw data units."""
        # z is (batch, n_var, latent_per_var): the per-variable L-dim latent feeds
        # the decoder directly (DependentDense projects the L channels to E).
        z_expanded = z.astype(jnp.float32)
        if self.use_bucket_decoder:
            means, cov_tril, A = self.decoder_network(z_expanded, is_training)  # (B, K, n_data)
            ds = jnp.abs(self.data_scale) + 1e-4
            ts = ds if not self.use_dependent_dense else jnp.abs(self.time_scale) + 1e-4
            means = means * ds
            cov_tril = cov_tril * ds
            A = A * (ds / ts)
            return means, cov_tril, A
        weights, means, covs = self.decoder_network(z_expanded, is_training)
        ds = jnp.abs(self.data_scale) + 1e-4
        ts = ds if not self.use_dependent_dense else jnp.abs(self.time_scale) + 1e-4
        means = means.at[..., :-1].multiply(ds)
        means = means.at[..., -1].multiply(ts)
        covs = covs.at[..., :-1, :-1].multiply(ds ** 2)
        covs = covs.at[..., -1, -1].multiply(ts ** 2)
        covs = covs.at[..., -1, :-1].multiply(ts * ds)
        covs = covs.at[..., :-1, -1].multiply(ts * ds)
        return weights, means, covs
