#@title Choose Target Image { vertical-output: true}
#url = 'https://github.com/google-research/self-organising-systems/blob/master/assets/growing_ca/planaria2_48.png?raw=true'
#target_img = load_image(url, 48)

target_img = load_emoji(TARGET_EMOJI)
imshow(zoom(to_rgb(target_img), 2), fmt='png')

#@title Initialize Training (JAX)
import optax

p = TARGET_PADDING
pad_target = jnp.pad(target_img, ((p, p), (p, p), (0, 0)))
h, w = pad_target.shape[:2]

seed = np.zeros([h, w, CHANNEL_N], np.float32)
seed[h//2, w//2, 3:] = 1.0          # NumPy, so in-place assignment is fine


def loss_f(x):
  # per-sample loss: mean over H, W, C — keep batch axis
  return jnp.mean(jnp.square(to_rgba(x) - pad_target), axis=(-2, -3, -1))


ca = CAModel()                       # defaults pull CHANNEL_N / CELL_FIRE_RATE

key = jax.random.PRNGKey(0)
key, init_key, trace_key = jax.random.split(key, 3)

# init traces __call__, so it needs every positional arg, including rng.
# trace_key's value is irrelevant here — only its shape/dtype matter.
params = ca.init(init_key, jnp.zeros([1, h, w, CHANNEL_N]), trace_key)

loss_log = []

lr = 2e-3
lr_sched = optax.piecewise_constant_schedule(
    init_value=lr,
    boundaries_and_scales={2000: 0.1}   # multiply lr by 0.1 at step 2000
)
optimizer = optax.adam(lr_sched)
opt_state = optimizer.init(params)

# loss of the bare seed, good baseline
loss0 = float(loss_f(seed[None])[0])

pool = SamplePool(x=np.repeat(seed[None, ...], POOL_SIZE, 0))

os.makedirs('train_log', exist_ok=True)
for f_ in os.listdir('train_log'):
  os.remove(os.path.join('train_log', f_))

#@title Training Loop (JAX)
from functools import partial


@partial(jax.jit, static_argnums=(4,))
def train_step(params, opt_state, x, key, iter_n):
    def loss_fn(params):
        def body(i, carry):
            x, k = carry
            k, sub = jax.random.split(k)
            x = ca.apply(params, x, sub)      # one CA step (stochastic update mask)
            return (x, k)
        x_final, _ = jax.lax.fori_loop(0, iter_n, body, (x, key))
        return jnp.mean(loss_f(x_final)), x_final

    (loss, x_final), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    # per-tensor gradient normalization (matches the original notebook)
    grads = jax.tree_util.tree_map(
        lambda g: g / (jnp.linalg.norm(g) + 1e-8), grads)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)
    return params, opt_state, x_final, loss


for i in range(8000 + 1):
    if USE_PATTERN_POOL:
        batch = pool.sample(BATCH_SIZE)
        x0 = batch.x
        # descending loss: worst pattern first
        loss_rank = np.asarray(loss_f(x0)).argsort()[::-1]
        x0 = x0[loss_rank]                 # fancy indexing -> fresh writable copy
        x0[:1] = seed                      # reset the worst sample to the seed
        if DAMAGE_N:
            key, k_dmg = jax.random.split(key)
            damage = 1.0 - np.asarray(
                make_circle_mask(k_dmg, DAMAGE_N, h, w))[..., None]
            x0[-DAMAGE_N:] *= damage       # damage the best-formed patterns
    else:
        x0 = np.repeat(seed[None, ...], BATCH_SIZE, 0)

    key, k_step = jax.random.split(key)
    # static rollout length: sampled in Python so fori_loop's trip count is
    # concrete at trace time (a traced count lowers to while_loop, which
    # doesn't support reverse-mode autodiff). One compile per distinct value,
    # 32 max, all cached after warmup.
    iter_n = int(np.random.randint(64, 96))
    params, opt_state, x, loss = train_step(params, opt_state, x0, k_step, iter_n)

    if USE_PATTERN_POOL:
        batch.x[:] = np.asarray(x)
        batch.commit()

    step_i = len(loss_log)
    loss_log.append(float(loss))

    if step_i % 10 == 0:
        generate_pool_figures(pool, step_i)
    if step_i % 100 == 0:
        clear_output()
        visualize_batch(x0, np.asarray(x), step_i)
        plot_loss(loss_log)
        save_params(params, 'train_log/%04d.pkl' % step_i)

    print('\r step: %d, log10(loss): %.3f' % (len(loss_log), np.log10(float(loss))),
          end='')

    #@title Training Progress (Checkpoints) — JAX (vmapped)

    def load_params(fn):
        with open(fn, 'rb') as f:
            return pickle.load(f)

    checkpoint_steps = [100, 500, 1000, 4000]
    checkpoints = [load_params('train_log/%04d.pkl' % i) for i in checkpoint_steps]

    # Stack the four param pytrees leaf-by-leaf: every weight tensor
    # gains a leading axis of size len(checkpoints).
    stacked = jax.tree_util.tree_map(
        lambda *leaves: jnp.stack(leaves), *checkpoints)

    @jax.jit
    def step_all(stacked_params, x, keys):
        # vmap over: params axis 0, state axis 0, one key per model.
        # Each model steps its own grid — 4 models in one device call.
        return jax.vmap(
            lambda p, xk, k: ca.apply(p, xk[None], k)[0]
        )(stacked_params, x, keys)

    out_fn = 'train_steps_damage_%d.mp4' % DAMAGE_N

    # One seed grid per checkpoint
    x = jnp.zeros([len(checkpoints), 72, 72, CHANNEL_N], jnp.float32)
    x = x.at[:, 36, 36, 3:].set(1.0)

    key = jax.random.PRNGKey(1)
    with VideoWriter(out_fn) as vid:
        for i in tqdm.trange(500):
            vis = np.hstack(np.asarray(to_rgb(x)))
            vid.add(zoom(vis, 2))
            key, sub = jax.random.split(key)
            keys = jax.random.split(sub, len(checkpoints))
            x = step_all(stacked, x, keys)

    mvp.ipython_display(out_fn)

    # training progress (batches)
    frames = sorted(glob.glob('train_log/batches_*.jpg'))
    mvp.ImageSequenceClip(frames, fps=10.0).write_videofile('batches.mp4')
    mvp.ipython_display('batches.mp4')

    # pool contents
    frames = sorted(glob.glob('train_log/*_pool.jpg'))[:80]
    mvp.ImageSequenceClip(frames, fps=20.0).write_videofile('pool.mp4')
    mvp.ipython_display('pool.mp4')
