import io
import PIL.Image
import jax.numpy as jnp
import numpy as np
import requests
from config import *
import jax.numpy as jnp

def load_image(url, max_size=TARGET_SIZE):
  r = requests.get(url)
  img = PIL.Image.open(io.BytesIO(r.content))
  img.thumbnail((max_size, max_size), PIL.Image.LANCZOS)
  img = np.float32(img)/255.0
  img[..., :3] *= img[..., 3:]
  return img

def load_emoji(emoji):
  code = hex(ord(emoji))[2:].lower()
  url = 'https://github.com/googlefonts/noto-emoji/blob/main/png/128/emoji_u%s.png?raw=true' % code
  return load_image(url)

def to_rgba(x):
  return x[..., :4]

def to_alpha(x):
  return jnp.clip(x[..., 3:4], 0.0, 1.0)

def to_rgb(x):
  rgb, a = x[..., :3], to_alpha(x)
  # alpha compositing onto a white background (RGB is premultiplied by alpha)
  return 1.0 - a + rgb

def make_seed(size, n=1):
  x = jnp.zeros([n, size, size, CHANNEL_N], jnp.float32)
  # single living cell in the center: alpha + all hidden channels = 1
  return x.at[:, size//2, size//2, 3:].set(1.0)
