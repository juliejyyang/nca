"""Render videos from the checkpoints written by training.py.

Reads train_log/*.pkl, so it can be re-run to re-render without retraining.
"""
import glob
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import PIL.Image
import tqdm
import moviepy.editor as mvp

from config import *
from data import *
from model import *
from media_utils import *

ca = CAModel()


def load_params(fn):
    with open(fn, 'rb') as f:
        return pickle.load(f)


#@title Training Progress (Checkpoints) — JAX (vmapped)
checkpoint_steps = [100, 500, 1000, 4000]
available = {int(fn.rsplit('/', 1)[-1].split('.')[0].split('\\')[-1]): fn
             for fn in sorted(glob.glob('train_log/*.pkl'))}
missing = [s for s in checkpoint_steps if s not in available]
if missing:
    print('skipping absent checkpoints: %s' % missing)
    checkpoint_steps = [s for s in checkpoint_steps if s in available]
if not checkpoint_steps:
    raise SystemExit('no checkpoints in train_log/ — run training.py first')

checkpoints = [load_params(available[s]) for s in checkpoint_steps]

# Stack the param pytrees leaf-by-leaf: every weight tensor
# gains a leading axis of size len(checkpoints).
stacked = jax.tree_util.tree_map(lambda *leaves: jnp.stack(leaves), *checkpoints)


@jax.jit
def step_all(stacked_params, x, keys):
    # vmap over: params axis 0, state axis 0, one key per model.
    # Each model steps its own grid — all checkpoints in one device call.
    return jax.vmap(
        lambda p, xk, k: ca.apply(p, xk[None], k)[0]
    )(stacked_params, x, keys)


out_fn = 'train_steps_damage_%d.mp4' % DAMAGE_N

# One seed grid per checkpoint
x = jnp.zeros([len(checkpoints), 72, 72, CHANNEL_N], jnp.float32)
x = x.at[:, 36, 36, 3:].set(1.0)

key = jax.random.PRNGKey(1)
with VideoWriter(out_fn) as vid:
    for _ in tqdm.trange(500):
        vis = np.hstack(np.asarray(to_rgb(x)))
        vid.add(zoom(vis, 2))
        key, sub = jax.random.split(key)
        keys = jax.random.split(sub, len(checkpoints))
        x = step_all(stacked, x, keys)

mvp.ipython_display(out_fn)

def video_from_jpgs(pattern, out_fn, fps, limit=None):
    """Encode a directory of JPEGs via FFMPEG_VideoWriter.

    Deliberately not moviepy's ImageSequenceClip.write_videofile: on some
    moviepy+decorator pairings (Kaggle's, not this repo's pinned one) the
    use_clip_fps_by_default decorator drops fps to None even when it is
    passed explicitly, and ffmpeg dies on '%.02f' % None. VideoWriter wraps
    FFMPEG_VideoWriter directly, which is the path the checkpoint video
    above already uses successfully.
    """
    frames = sorted(glob.glob(pattern))[:limit]
    if not frames:
        print('no frames matching %s -- skipping %s' % (pattern, out_fn))
        return
    with VideoWriter(out_fn, fps=fps) as vid:
        for fn in frames:
            vid.add(np.asarray(PIL.Image.open(fn)))
    print('wrote %s (%d frames)' % (out_fn, len(frames)))
    mvp.ipython_display(out_fn)


video_from_jpgs('train_log/batches_*.jpg', 'batches.mp4', 10.0)
video_from_jpgs('train_log/*_pool.jpg', 'pool.mp4', 20.0, limit=80)
