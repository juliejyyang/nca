import os
import sys
import glob
import pickle
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm
import moviepy.editor as mvp
from config import *
from data import *
from model import *
from media_utils import *
from training_utils import *

# A CPU fallback is silent otherwise -- it just runs ~100x slower, which is
# easy to mistake for "training is slow" rather than "no GPU was found".
print('jax %s | backend: %s | devices: %s'
      % (jax.__version__, jax.default_backend(), jax.devices()), flush=True)
if jax.default_backend() == 'cpu':
    print('WARNING: running on CPU. An 8000-step run takes days at this rate.',
          flush=True)

# Checked before any real work so a refusal costs nothing.
os.makedirs('train_log', exist_ok=True)
existing = os.listdir('train_log')
if existing and '--fresh' not in sys.argv:
  raise SystemExit(
      'train_log/ already holds %d files, including %d checkpoint(s).\n'
      'Training wipes it on startup, so refusing to clobber a previous run.\n'
      'Pass --fresh to discard them, or move the directory aside to keep it.'
      % (len(existing), sum(f.endswith('.pkl') for f in existing)))
for f_ in existing:
  os.remove(os.path.join('train_log', f_))

target_img = load_emoji(TARGET_EMOJI)
imshow(zoom(to_rgb(target_img), 2), fmt='png')

#@title Initialize Training (JAX)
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

    # flush=True: stdout is a pipe (not a tty) under `!python`, so it is
    # block-buffered and a '\r'-terminated line would otherwise never appear.
    print('\r step: %d, log10(loss): %.3f' % (len(loss_log), np.log10(float(loss))),
          end='', flush=True)

# final checkpoint, so eval.py always has the end state to load
save_params(params, 'train_log/%04d.pkl' % len(loss_log))
print('\ndone. run eval.py to render videos.')
