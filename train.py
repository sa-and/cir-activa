import os
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.95'
os.environ['XLA_FLAGS'] = (
    os.environ.get('XLA_FLAGS', '')
    + ' --xla_gpu_enable_latency_hiding_scheduler=true'
)

import jax

# Multi-host bootstrap: only initialize if launched under SLURM with >1 task.
# Single-node single-process runs are unaffected.
if int(os.environ.get("SLURM_NTASKS", "1")) > 1:
    jax.distributed.initialize(
        coordinator_address=os.environ["JAX_COORDINATOR_ADDR"],
        num_processes=int(os.environ["SLURM_NTASKS"]),
        process_id=int(os.environ["SLURM_PROCID"]),
        local_device_ids=[int(os.environ["SLURM_LOCALID"])],
    )

jax.config.update("jax_compilation_cache_dir", "/home/asr448/.jax_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)

import jax.random
import optax
import functools
from tqdm import tqdm
from dataclasses import dataclass
import tyro
from models import SimpleCVAE
from flax.training import train_state
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend
from jax.sharding import PartitionSpec as P
from jax.sharding import NamedSharding
import jax.numpy as jnp
import numpy as np
import joblib
import jax_dataloader as jdl
from utils import visualize_predictions, encoding_evaluation, inference_evaluation, save_model_state


# jax.config.update("jax_disable_jit", True)
# jax.config.update('jax_num_cpu_devices', 6)
# jax.config.update("jax_debug_nans", True)

def warmup_kl_schedule(epoch: int, warmup_epochs: int, final_beta: float = 1.0) -> float:
    """
    Implements smooth sigmoid warm-up schedule for beta to prevent latent collapse.
    
    Args:
        epoch: Current training epoch
        warmup_epochs: Number of epochs for warm-up phase
        final_beta: Final beta value after warm-up
        
    Returns:
        Beta value for current epoch
    """
    if epoch >= warmup_epochs:
        return final_beta
    
    # Sigmoid warm-up: smooth transition from 0 to final_beta
    x = (epoch / warmup_epochs) * 12.0 - 6.0  # Maps [0, warmup] to [-6, 6]
    sigmoid = 1.0 / (1.0 + jnp.exp(-x))
    return sigmoid * final_beta


def loss_calc(state, params, batch, beta, rng, free_bits: float = 0.0,
              use_bucket_decoder: bool = False):
    dm, x, graphs, intervention_vectors = batch
    rng, vaekey, dropoutkey = jax.random.split(rng, 3)

    # dec_a/b/c are (weights, means, covs) for the GMM decoder, or
    # (means, cov_tril, A) for the bucketed decoder (raw-space params).
    dec_a, dec_b, dec_c, latent_means, latent_covs, z_sample = state.apply_fn(
        {'params': params},
        x=x,
        dm=dm,
        intervention_vector=intervention_vectors,
        is_training=True,
        rng=vaekey,
        rngs={"dropout": dropoutkey},
    )

    # Both decoders work directly in raw units and encapsulate the data transform
    # (sqrt/identity) + its Jacobian inside their distribution object, so the loss
    # is the same one-liner regardless of decoder family.
    if use_bucket_decoder:
        distr = state.apply_fn({"params": params}, method="get_bucketed_distr",
                               means=dec_a, cov_tril=dec_b, A=dec_c)
    else:
        distr = state.apply_fn({"params": params}, method="get_decoded_distr",
                               weights=dec_a, means=dec_b, covs=dec_c)
    log_probs = jax.vmap(lambda sample: distr.log_prob(sample), in_axes=1, out_axes=1)(
        x.astype(jnp.float32))
    reconstruction_loss = -jnp.mean(log_probs)

    # KL divergence
    # Split dropout key for encoder
    rng, dropoutkey_enc = jax.random.split(rng)
    q_z_given_x_u = state.apply_fn({"params": params}, method="get_encoded_distribution",
                                   mean=latent_means, cov=latent_covs, rngs={"dropout": dropoutkey_enc})

    # Split dropout key for prior
    rng, dropoutkey_prior = jax.random.split(rng)
    z_sample_f32 = z_sample.astype(jnp.float32)
    # Conditional CNF prior: log p(z|c) only enters the KL term — same ELBO.
    log_probs_prior = state.apply_fn(
        {'params': params},
        method="prior_log_prob",
        z=z_sample_f32,
        dm=dm,
        intervention_vector=intervention_vectors,
        is_training=True,
        rngs={"dropout": dropoutkey_prior})

    log_probs_q = q_z_given_x_u.log_prob(z_sample_f32)
    T = x.shape[1]
    kl_per_sample = jnp.mean(log_probs_q - log_probs_prior)   # nats per sample (full latent)
    kl = kl_per_sample / T                                    # per-timestep, for logging & ELBO balance

    # Free bits: floor the retained latent information at `free_bits` nats/sample.
    # Above the budget the term is unchanged; below it the gradient vanishes, so the
    # optimizer gets no reward for collapsing the latent to an uninformative posterior
    # (the observed collapse mode: KL -> 0, encoder ignores input, decoder ignores z).
    # `free_bits=0` => off. Healthy KL here is ~2.2 nats/sample.
    kl_eff = jnp.maximum(kl_per_sample, free_bits) / T

    total_loss = reconstruction_loss + beta * kl_eff
    return total_loss, (reconstruction_loss, kl)


def _rbf_mmd2(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Unbiased-ish RBF-kernel MMD^2 between point sets x, y of shape (n, d).
    Bandwidth chosen via median heuristic over the pooled pairwise distances."""
    x = x.astype(jnp.float32)
    y = y.astype(jnp.float32)
    xx = jnp.sum(x * x, axis=-1)
    yy = jnp.sum(y * y, axis=-1)
    d_xx = xx[:, None] + xx[None, :] - 2.0 * (x @ x.T)
    d_yy = yy[:, None] + yy[None, :] - 2.0 * (y @ y.T)
    d_xy = xx[:, None] + yy[None, :] - 2.0 * (x @ y.T)
    pooled = jnp.concatenate([d_xx.reshape(-1), d_yy.reshape(-1), d_xy.reshape(-1)])
    sigma2 = jnp.maximum(0.5 * jnp.median(pooled), 1e-6)
    k_xx = jnp.exp(-d_xx / (2.0 * sigma2))
    k_yy = jnp.exp(-d_yy / (2.0 * sigma2))
    k_xy = jnp.exp(-d_xy / (2.0 * sigma2))
    return jnp.mean(k_xx) + jnp.mean(k_yy) - 2.0 * jnp.mean(k_xy)


@functools.partial(jax.jit, static_argnames=("n_prior_samples",))
def compute_posterior_prior_mmd(state, batch, rng, n_prior_samples: int = 1):
    """Draw posterior z samples via the encoder path and prior z samples,
    then return MMD^2 between the two batches in latent space."""
    dm, x, _, intervention_vectors = batch
    rng, enc_key, prior_key, dropout_q, dropout_p, sample_key = jax.random.split(rng, 6)

    # Posterior sample: reparameterized z from q(z | x, dm, iv)
    _, _, _, latent_means, latent_covs, z_post = state.apply_fn(
        {'params': state.params},
        x=x, dm=dm,
        intervention_vector=intervention_vectors,
        is_training=False,
        rng=enc_key,
        rngs={"dropout": dropout_q},
    )

    # Prior sample: one z per batch element from the CNF prior.
    z_prior = state.apply_fn(
        {'params': state.params},
        method="prior_sample",
        dm=dm,
        intervention_vector=intervention_vectors,
        rng=sample_key,
        n=1,
        is_training=False,
        rngs={"dropout": dropout_p},
    )[0]  # (batch, n_vars)

    z_post_flat = z_post.reshape(z_post.shape[0], -1).astype(jnp.float32)
    z_prior_flat = z_prior.reshape(z_prior.shape[0], -1).astype(jnp.float32)
    return _rbf_mmd2(z_post_flat, z_prior_flat)


@functools.partial(jax.jit, donate_argnums=(0,), static_argnames=("use_bucket_decoder",))
def train_step(state, batch, beta, rng, free_bits: float = 0.0,
               use_bucket_decoder: bool = False):
    """
    Performs a single training step for the conditional VAE with CNF prior.
    """
    loss_fn = lambda params: loss_calc(state, params, batch, beta, rng,
                                       free_bits=free_bits,
                                       use_bucket_decoder=use_bucket_decoder)
    (loss, (recon_loss, kl_loss)), grads = \
        jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss, recon_loss, kl_loss, grads



@dataclass
class Args:
    # ===================================================================== #
    # ABLATION SWITCHES — the two experimental knobs (cross for the 2x2).
    # ===================================================================== #
    expressive_model: bool = True
    """ABLATION 1 (expressiveness), on/off as a single block. True (default, the
    strong model): conditional CNF flow prior + multi-axis latent (latent_per_var)
    + the flow-only stabilizers (free_bits, posterior_std_max). False (weaker
    baseline): conditional diagonal GMM prior (no pseudo-inputs, no gating) + scalar
    latent (latent_per_var=1) + stabilizers off. Derived into the model config in
    main(); overrides latent_per_var / free_bits / posterior_std_max when False."""
    use_bucket_decoder: bool = True
    """ABLATION 2 (bucketed-time decoder). False = per-z GMM over (X, t). True =
    bucketed joint (BucketedJointGaussianUniform): hard-routes time into
    `decoder_mixture_components` equal-width buckets over [bucket_t_min, bucket_t_max],
    each with its own data conditional + linear-in-t shift, so time-conditional
    moments vary by construction — built to sidestep the GMM time-mean collapse.
    Only the decoder/likelihood family changes; encoder/posterior/prior and the ELBO
    are unchanged. The dependent-dense data/time split + separate time_scale stay on
    in both arms (backbone)."""

    # ===================================================================== #
    # DATA & CHECKPOINT PATHS
    # ===================================================================== #
    train_data_path: str = './data/generated/noncyclical025_mean_5000_5perscm_5inttraj_subsampled_train.joblib'
    """Filepath to the train data."""
    val_data_path: str = './data/generated/noncyclical025_mean_5000_5perscm_5inttraj_subsampled_val.joblib'
    """Filepath to the validation data."""
    save_path: str = './models/delme63.pkl'
    """Path to save the checkpoint (best checkpoint is the same with _best suffix)."""

    # ===================================================================== #
    # TRAINING LOOP & OPTIMIZER
    # ===================================================================== #
    epochs: int = 5000
    """Number of training epochs"""
    batch_size: int = 128
    """Minibatch size"""
    learning_rate: float = 1e-3
    """Learning rate for the optimizer."""
    seed: int = 42
    """Seed for the random number generator."""
    comp_dtype = jnp.bfloat16
    """Compute dtype (class var, not a CLI flag)."""

    # ---- KL warmup / beta schedule
    use_warmup: bool = True
    """Use warmup schedule instead of fixed beta"""
    beta: float = 25.0
    """Beta for the KL term in the loss (only used if use_warmup=False)"""
    final_beta: float = 25.0
    """Final beta value after warmup"""
    warmup_epochs: int = 4500
    """Number of epochs for warmup phase (typically 20-30% of total epochs)"""

    # ===================================================================== #
    # LOGGING & EVAL
    # ===================================================================== #
    track: bool = True
    """Toggle logging on wandb"""
    logging_freq: int = 100
    """Logging frequency in epochs."""
    samples_from_prior: int = 6
    """Number of prior samples drawn per SCM during inference evaluation."""

    # ===================================================================== #
    # MODEL — transformer backbone
    # ===================================================================== #
    hidden_dim: int = 128
    """Number of hidden nodes in the FFNN of the transformer blocks."""
    embedding_dim: int = 28
    """Embedding dimension of each column feature."""
    attention_heads: int = 4
    """Number of attention heads in the transformers"""
    encoder_attention_layers: int = 4
    """Number of attention layers in the encoder transformer. Must be a multiple of 2."""
    decoder_attention_layers: int = 4
    """Number of attention layers in the decoder transformer."""
    dropout: float = 0.1
    """Dropout rate for the VAE."""

    # ===================================================================== #
    # MODEL — latent / posterior
    # ===================================================================== #
    latent_per_var: int = 8
    """Latent channels per variable (L). The latent z is (B, V, L) — an L-dim
    vector per variable instead of a single scalar — so the decoder receives
    enough per-variable information to express a time-shape, not just a level
    (fixes the diagnosed decoder expressiveness bottleneck). The posterior/prior
    are diagonal Gaussians over (V, L): equivariant over variables, invariant over
    samples. Also sets the encoder's per-variable summary width (single knob — the
    deterministic encoder feature and the latent bottleneck always match). NOTE:
    forced to 1 when expressive_model=False."""

    # ===================================================================== #
    # MODEL — decoder
    # ===================================================================== #
    decoder_mixture_components: int = 8
    """Number of mixture components for the decoder distribution = number of time
    buckets when use_bucket_decoder=True."""
    data_transform: str = "sqrt"
    """Data-space transform, shared by BOTH decoders (backbone): 'sqrt' (Y=sqrt(X)
    is Gaussian, enforcing CIR positivity, with the change-of-variables Jacobian) or
    'identity' (raw Gaussian). Applied to the data dims only (time untouched) and
    encapsulated inside the decoder distribution, so the bucket and GMM decoders use
    the same mechanism. The bucket time support [t_min, t_max] is derived from data."""

    # ===================================================================== #
    # MODEL — prior heads
    # ===================================================================== #
    flow_attention_layers: int = 2
    """[flow prior, expressive_model=True] Number of equivariant self-attention
    layers in the CNF velocity field."""
    n_ode_steps: int = 8
    """[flow prior, expressive_model=True] Fixed RK4 integration steps for the CNF
    forward/log_prob solve."""
    prior_mixture_components: int = 8
    """[GMM prior, expressive_model=False] K for the conditional GMM prior. Unused
    when expressive_model (the CNF flow prior has no mixture components)."""

    # ===================================================================== #
    # STABILIZERS / GUARDRAILS (active only when expressive_model=True;
    # forced off in the GMM baseline arm — see main()).
    # ===================================================================== #
    free_bits: float = 0.5
    """KL floor in nats per sample (full latent). The KL term is replaced by
    max(KL, free_bits) in the loss, so the optimizer gets no reward for driving
    KL below this budget — preventing posterior collapse (encoder ignores input,
    decoder ignores z). Measured healthy KL ~2.2 nats; collapsed ~0. A budget of
    ~1.5 sits below healthy (inactive in normal training) but blocks the slide to
    0. Set 0.0 to disable. NOTE: this floors the AGGREGATE KL over all V*L dims,
    not per-dimension. Forced to 0.0 when expressive_model=False."""
    posterior_std_max: float = 3.0
    """Smooth ceiling on the posterior std. With a learned flow prior there is no
    fixed N(0,I) prior to penalize large variance, so the posterior std can run
    away (observed: std 0.3 -> 500, killing the latent's query info). A finite cap
    anchors the scale; healthy training (std ~0.3-0.6) never hits it. -1.0 disables
    it. Bounds the latent SCALE; free_bits bounds the latent INFORMATION (the
    observed collapses showed both directions need covering). Forced to -1.0 when
    expressive_model=False."""
    flow_velocity_max: float = 5.0
    """[flow prior] Smooth ceiling on the CNF velocity-field magnitude (per variable).
    The flow integrates dz/dtau over tau in [0,1], so a bound B on |v| bounds the
    per-dim displacement by ~B and the prior std cannot run away (an observed flow
    blow-up: time-dim prior std -> 1267). With base N(0,I), B=5 admits prior std up
    to ~6 (healthy dims sit ~1-2.6) — a guardrail that never binds normally. -1.0
    disables it."""


def _to_local(tree):
    """Extract local-device copies of replicated multi-host arrays so that
    rank-0-only code (eval, save) can run without participating in collective
    jit dispatches the other hosts won't join. For a replicated array, the
    first addressable shard is the full data on the local device.
    """
    def _f(x):
        if hasattr(x, 'addressable_shards') and len(x.addressable_shards) > 0:
            return x.addressable_shards[0].data
        return x
    return jax.tree.map(_f, tree)



def main():
    args = tyro.cli(Args)
    is_main = jax.process_index() == 0
    n_proc = jax.process_count()
    proc_id = jax.process_index()
    if is_main:
        print(f"JAX cluster: {n_proc} process(es), {jax.device_count()} global devices, {jax.local_device_count()} local")
    if args.track and is_main:
        import wandb
        ablation_tags = (
            ["expressive" if args.expressive_model else "gmm_baseline"]
            + ["bucket_decoder" if args.use_bucket_decoder else "gmm_decoder"]
        )
        wandb.init(
            project="cds_timeseries",
            config=vars(args),
            tags=ablation_tags,
            # name=run_name,
            save_code=True,
        )
    # Identical across processes — required so model.init produces identical params on every host.
    rng = jax.random.PRNGKey(args.seed)

    # Global mesh across all hosts. jax.devices() returns the union of devices
    # across all processes after jax.distributed.initialize.
    devices = jax.devices()
    if is_main:
        print(f"Available Devices: {devices}")
    mesh = jax.make_mesh((len(devices),), ("batch",))

    # Each host loads its own shard of the data along the batch axis.
    def _load_shard(path):
        arrs = tuple(map(lambda arr: jnp.array(arr, dtype=args.comp_dtype), zip(*joblib.load(path))))
        return tuple(a[proc_id::n_proc] for a in arrs)
    train_data = _load_shard(args.train_data_path)
    val_data = _load_shard(args.val_data_path)

    batch_size = min(args.batch_size, len(train_data[0]))
    train_data = jdl.ArrayDataset(*train_data, asnumpy=False)
    val_data = jdl.ArrayDataset(*val_data, asnumpy=False)
    # jax_dataloader's shuffle uses jrand.permutation, which crashes under
    # multi-host JAX. Use a numpy-shuffled generator instead — shuffle is just
    # an index permutation (off the GPU hot path), so this costs nothing.
    _loader_rng = np.random.default_rng(args.seed + proc_id)
    def train_data_loader():
        N = len(train_data)
        idx = _loader_rng.permutation(N)
        for i in range(0, N - batch_size + 1, batch_size):
            yield train_data[idx[i:i + batch_size]]

    # Set up the VAE
    input_data_dim = output_data_dim = train_data.arrays[0].shape[-1]

    # Bucketed decoder time support: derive [t_min, t_max] from the training data
    # (time is the last variable in x), with a tiny margin so edge points stay in
    # support after float casts. Used only when use_bucket_decoder=True.
    t_lo = float(train_data.arrays[1][..., -1].min())
    t_hi = float(train_data.arrays[1][..., -1].max())
    t_span = t_hi - t_lo
    bucket_t_min = t_lo - 1e-3 * t_span
    bucket_t_max = t_hi + 1e-3 * t_span
    if is_main and args.use_bucket_decoder:
        print(f"[bucket time-support] t_min={bucket_t_min:.4f}, t_max={bucket_t_max:.4f}, span={t_span:.4f}", flush=True)

    # ABLATION 1 (expressiveness) derives a whole block of settings from one flag.
    # Expressive ON: CNF flow prior + multi-axis latent + flow-only stabilizers.
    # Expressive OFF: conditional diagonal GMM prior + scalar latent (L=1) + no
    # stabilizers (the GMM prior anchors the latent scale, so free_bits / the
    # posterior-std ceiling are not needed and would conflate the comparison).
    expressive = args.expressive_model
    latent_per_var = args.latent_per_var if expressive else 1
    free_bits = args.free_bits if expressive else 0.0
    posterior_std_max = args.posterior_std_max if expressive else -1.0
    if is_main:
        print(f"[ablation] expressive_model={expressive} "
              f"(prior={'flow' if expressive else 'gmm'}, latent_per_var={latent_per_var}, "
              f"free_bits={free_bits}, posterior_std_max={posterior_std_max}); "
              f"use_bucket_decoder={args.use_bucket_decoder}", flush=True)

    vae_config = {'data_dim': output_data_dim,
                  'hidden_dim': args.hidden_dim,
                  'embedding_dim': args.embedding_dim,
                  'dropout': args.dropout,
                  'attention_heads': args.attention_heads,
                  'encoder_attention_layers': args.encoder_attention_layers,
                  'decoder_attention_layers': args.decoder_attention_layers,
                  'decoder_mixture_components': args.decoder_mixture_components,
                  'comp_dtype': args.comp_dtype,
                  'use_dependent_dense': True,
                  'use_flow_prior': expressive,
                  'prior_mixture_components': args.prior_mixture_components,
                  'flow_attention_layers': args.flow_attention_layers,
                  'n_ode_steps': args.n_ode_steps,
                  'flow_velocity_max': args.flow_velocity_max,
                  'posterior_std_max': posterior_std_max,
                  'use_bucket_decoder': args.use_bucket_decoder,
                  'data_transform': args.data_transform,
                  'bucket_t_min': bucket_t_min,
                  'bucket_t_max': bucket_t_max,
                  'latent_per_var': latent_per_var}

    model = SimpleCVAE(**vae_config)

        # Initialize model
    rng, init_rng, model_rng = jax.random.split(rng, 3)
    # Wrap init under a jit with replicated output sharding so XLA knows
    # the whole computation runs as one replicated job (every device gets
    # the same params), rather than letting internal jits (e.g. jit_einsum
    # inside flax attention) dispatch independently and choke on the
    # 8-device global view.
    replicated = NamedSharding(mesh, P())

    @functools.partial(jax.jit, out_shardings=replicated)
    def _do_init(rng_init, rng_model):
        x = jnp.zeros((batch_size, train_data.arrays[1].shape[1], input_data_dim), dtype=args.comp_dtype)
        dm = jnp.ones((batch_size, train_data.arrays[0].shape[1], input_data_dim), dtype=args.comp_dtype)
        iv = jnp.zeros((batch_size, input_data_dim), dtype=args.comp_dtype)
        return model.init(rng_init, x, dm, iv, True, rng_model, method=model.init_networks)

    params = _do_init(init_rng, model_rng)['params']

    # Set up optimizer
    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.learning_rate,
        warmup_steps=500,
        decay_steps=args.epochs * max(1, len(train_data) // batch_size),
        end_value=args.learning_rate * 0.01,
    )
    optimizer = optax.chain(
        optax.zero_nans(),
        optax.clip_by_global_norm(1.0),
        optax.adamw(lr_schedule),
    )

    state = train_state.TrainState.create(apply_fn=model.apply, params=params, tx=optimizer)

    best_val_nll = float('inf')
    best_save_path = args.save_path.replace('.pkl', '_best.pkl')

    # main training loop
    with mesh:
        for epoch in tqdm(range(args.epochs)):
            if is_main:
                print(f"[heartbeat] epoch {epoch} starting", flush=True)
            # Calculate current beta value
            if args.use_warmup:
                current_beta = warmup_kl_schedule(
                    epoch=epoch,
                    warmup_epochs=args.warmup_epochs,
                    final_beta=args.final_beta
                )
            else:
                current_beta = args.beta

            beta_arr = jnp.asarray(current_beta, dtype=jnp.float32)

            batch_sharding = NamedSharding(mesh, P('batch'))
            for batch in train_data_loader():
                # Each host has its own local shard (different data per host).
                # Assemble into a global sharded array — make_array_from_process_local_data
                # treats each host's batch as the local slice of axis 0.
                sharded_batch = tuple(
                    jax.make_array_from_process_local_data(batch_sharding, jnp.asarray(b))
                    for b in batch
                )
                rng, step_rng = jax.random.split(rng)
                state, loss, recon_loss, kl_loss, grads = train_step(
                    state, sharded_batch, beta_arr, step_rng,
                    free_bits=free_bits,
                    use_bucket_decoder=args.use_bucket_decoder,
                )
            
            # LOGGING — only rank 0 writes to wandb / disk. Non-main hosts skip
            # evaluation/save entirely; collectives inside the jit'd train_step
            # keep all hosts in sync each step.
            if args.track and is_main:
                if epoch % args.logging_freq == 0:
                    print(f"Epoch {epoch + 1}, Loss: {loss:.4f}", flush=True)
                    rng, sample_rng, mmd_rng = jax.random.split(rng, 3)
                    # Build single-device local copies so rank-0-only jits in
                    # eval/save don't trigger multi-host dispatch (which would
                    # deadlock — the other 7 hosts won't join those calls).
                    local_params = _to_local(state.params)
                    local_state = state.replace(params=local_params)
                    encoding_evaluation(model, local_params, test_data=train_data, num_graphs=3,
                                                n_samples=100, prefix='train/')
                    encoding_evaluation(model, local_params, test_data=val_data, num_graphs=3,
                                                n_samples=100)
                    val_nll = inference_evaluation(model, local_params, data=val_data, rng=sample_rng, samples_from_prior=args.samples_from_prior)

                    # Posterior-vs-prior MMD in latent space: diagnoses whether the
                    # two distributions are drifting apart or overlap but decoder has
                    # overfit. Use a single batch from the training loader.
                    mmd_batch = next(train_data_loader())
                    mmd_val = float(compute_posterior_prior_mmd(local_state, mmd_batch, mmd_rng))
                    wandb.log({'diag/posterior_prior_mmd': mmd_val}, commit=False)

                    save_model_state(args.save_path, model, local_state)
                    if val_nll < best_val_nll:
                        best_val_nll = val_nll
                        save_model_state(best_save_path, model, local_state)
                        wandb.log({'inference/best_val_nll': best_val_nll}, commit=False)

                wandb.log({"train/loss": loss,
                           "train/epoch": epoch,
                           "train/recon_loss": recon_loss,
                           "train/kl_loss": kl_loss,
                           "train/beta": current_beta}, commit=True)


    if is_main:
        encoding_evaluation(model, state.params, test_data=val_data, num_graphs=3, n_samples=100)
    

if __name__ == '__main__':
    main()
