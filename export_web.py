"""Export the trained CA weights as JSON for a browser demo.

The .pkl checkpoints are pickled NumPy trees -- a Python-only format. This
rewrites the four learned arrays as plain JSON so JS can fetch() them.

Only Conv_0 and Conv_1 are learned. The perception step (identity + Sobel x/y)
is a fixed kernel, so the demo reimplements it rather than loading it.
"""
import glob
import json
import os
import pickle

import numpy as np

# Highest-numbered checkpoint = latest. Sorting by the int, not the string,
# so 8001 beats 900 (lexicographically '900' would win).
ckpts = glob.glob('train_log/*.pkl')
if not ckpts:
    raise SystemExit('no checkpoints in train_log/ -- run training.py first')
latest = max(ckpts, key=lambda f: int(os.path.basename(f).split('.')[0]))

params = pickle.load(open(latest, 'rb'))['params']

# (1, 1, in, out) -> (in, out). The two leading axes are the spatial dims of a
# 1x1 conv and are always 1, so a 1x1 conv is just a per-cell matmul.
w1 = params['Conv_0']['kernel'].reshape(48, 128)
b1 = params['Conv_0']['bias']
w2 = params['Conv_1']['kernel'].reshape(128, 16)
b2 = params['Conv_1']['bias']

out = {
    'source': os.path.basename(latest),
    'channel_n': int(w2.shape[1]),
    'hidden_n': int(w1.shape[1]),
    'fire_rate': 0.5,
    # .tolist() because json has no NumPy type
    'w1': w1.tolist(), 'b1': b1.tolist(),
    'w2': w2.tolist(), 'b2': b2.tolist(),
}

with open('weights.json', 'w') as f:
    json.dump(out, f)

n = w1.size + b1.size + w2.size + b2.size
print('%s -> weights.json (%d params, %.1f KB)'
      % (latest, n, os.path.getsize('weights.json') / 1024))
