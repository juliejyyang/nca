import os
import glob
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pylab as pl
from data import *
from media_utils import *

# training utilities
# (sample pool, model export, damage)
from google.protobuf.json_format import MessageToDict

class SamplePool:
    def __init__(self, *, _parent=None, _parent_idx=None, **slots):
        self._parent = _parent
        self._parent_idx = _parent_idx
        self._slot_names = slots.keys()
        self._size = None
        for k, v in slots.items():
            if self._size is None:
                self._size = len(v)
            assert self._size == len(v)
            setattr(self, k, np.asarray(v))

    def sample(self, n):
        # pick n random integers from _size, replace = False (no dups)
        idx = np.random.choice(self._size, n, False)

        # after choosing random rows, copy them out, wrap the copy with a return address
        batch = {k: getattr(self, k)[idx] for k in self._slot_names}
        batch = SamplePool(**batch, _parent=self, _parent_idx = idx)
        return batch

    # scatter back into pool.x at original indices
    def commit(self):
        for k in self._slot_names:
            getattr(self._parent, k)[self._parent_idx] = getattr(self, k)

# for regeneration, create n random filled circles as binary masks, one per batch element
# 1.0 is inside circle, 0.0 is outside, these are the "damage" masks
def make_circle_mask(key, n, h, w):
    x = jnp.linspace(-1.0, 1.0, w)[None, None, :]
    y = jnp.linspace(-1.0, 1.0, h)[None, :, None]

        # JAX PRNG discipline, one key must never be used twice
    k1, k2 = jax.random.split(key)
    center = jax.random.uniform(k1, [2, n, 1, 1], minval = -0.5, maxval = 0.5)
    r = jax.random.uniform(k2, [n, 1, 1], minval = 0.1, maxval = 0.4)

    # trick so you don't have to loop over pixels and ask it its within distance r
    # instead, transform the coordinates (good for CUDA and array programming)
    x, y = (x - center[0]) / r, (y - center[1]) / r
    mask = ( x * x + y * y < 1.0).astype(jnp.float32)
    return mask

import pickle

def save_params(params, fn):
    with open(fn, 'wb') as f:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)

# and for the CUDA side — flat binary dump:
def export_for_cuda(params, fn):
  p = jax.tree_util.tree_map(np.asarray, params)
  w1 = p['params']['Conv_0']['kernel'].reshape(48, 128)   # (1,1,48,128) -> matrix
  b1 = p['params']['Conv_0']['bias']
  w2 = p['params']['Conv_1']['kernel'].reshape(128, 16)
  b2 = p['params']['Conv_1']['bias']
  with open(fn, 'wb') as f:
    for a in (w1, b1, w2, b2):
      a.astype(np.float32).tofile(f)

os.makedirs('train_log', exist_ok=True)

def generate_pool_figures(pool, step_i):
  tiled_pool = tile2d(np.asarray(to_rgb(pool.x[:49])))
  fade = np.linspace(1.0, 0.0, 72)
  ones = np.ones(72)
  tiled_pool[:, :72] += (-tiled_pool[:, :72] + ones[None, :, None]) * fade[None, :, None]
  tiled_pool[:, -72:] += (-tiled_pool[:, -72:] + ones[None, :, None]) * fade[None, ::-1, None]
  tiled_pool[:72, :] += (-tiled_pool[:72, :] + ones[:, None, None]) * fade[:, None, None]
  tiled_pool[-72:, :] += (-tiled_pool[-72:, :] + ones[:, None, None]) * fade[::-1, None, None]
  imwrite('train_log/%04d_pool.jpg'%step_i, tiled_pool)

def visualize_batch(x0, x, step_i):
  vis0 = np.hstack(np.asarray(to_rgb(x0)))
  vis1 = np.hstack(np.asarray(to_rgb(x)))
  vis = np.vstack([vis0, vis1])
  imwrite('train_log/batches_%04d.jpg'%step_i, vis)
  print('batch (before/after):')
  imshow(vis)

def plot_loss(loss_log):
  fig = pl.figure(figsize=(10, 4))
  pl.title('Loss history (log10)')
  pl.plot(np.log10(loss_log), '.', alpha=0.1)
  pl.savefig('train_log/loss.png')
  if IN_NOTEBOOK:
    pl.show()
  # 8000 steps / 100 = 80 figures otherwise, all held open by pyplot
  pl.close(fig)
