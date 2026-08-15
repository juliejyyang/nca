import jax
import jax.numpy as jnp
from flax import linen as nn
from jax import lax
from config import *
import jax
import jax.numpy as jnp

def get_living_mask(x):
  alpha = x[..., 3:4]
  # a cell is "alive" if any cell in its 3x3 neighborhood has alpha > 0.1
  return nn.max_pool(alpha, window_shape=(3, 3), strides=(1, 1), padding='SAME') > 0.1

class CAModel(nn.Module):
  # for flax, the fields are the constructor args
  channel_n: int = CHANNEL_N
  fire_rate: float = CELL_FIRE_RATE

  @nn.compact
  def __call__(self, x, rng, angle=0.0, step_size=1.0, fire_rate=None):
    pre_life_mask = get_living_mask(x)

    # fixed depthwise conv producing a 48-channel perception map:
    # each cell's own value + x and y Sobel gradients of all 16 channels
    y = self.perceive(x, angle)

    # per-cell MLP implemented as 1x1 convs
    dx = nn.Conv(128, kernel_size=(1, 1))(y)
    dx = nn.relu(dx)
    # final layer zero-initialized so the initial update is "do nothing"
    dx = nn.Conv(self.channel_n, kernel_size=(1, 1),
                 kernel_init=nn.initializers.zeros)(dx)
    dx = dx * step_size

    if fire_rate is None:
      fire_rate = self.fire_rate

    # one Bernoulli draw per cell (shape (B, H, W, 1) broadcasts over channels)
    update_mask = jax.random.uniform(rng, x[..., :1].shape) <= fire_rate
    x = x + dx * update_mask

    post_life_mask = get_living_mask(x)
    # cell survives only if alive both before and after the update
    life_mask = pre_life_mask & post_life_mask

    return x * life_mask

  def perceive(self, x, angle=0.0):
    identity = jnp.float32([[0, 0, 0],
                            [0, 1, 0],
                            [0, 0, 0]])
    dx = jnp.float32([[-1, 0, 1],
                      [-2, 0, 2],
                      [-1, 0, 1]]) / 8.0  # normalized Sobel
    dy = dx.T

    cos, sin = jnp.cos(angle), jnp.sin(angle)
    # stack the three filters along a new last axis -> (3, 3, 3)
    kernel = jnp.stack([identity, cos*dx - sin*dy, sin*dx + cos*dy], -1)

    # (3, 3, 3) -> (3, 3, 1, 3) -> tile input axis -> (3, 3, channel_n, 3)
    kernel = jnp.tile(kernel[:, :, None, :], (1, 1, self.channel_n, 1))

    # depthwise conv wants HWIO with I = in_channels / feature_group_count = 1,
    # so fold groups into the output axis: (3, 3, 1, channel_n*3)
    kernel = kernel.reshape(3, 3, 1, self.channel_n*3)

    # feature_group_count = channel_n makes this a depthwise conv:
    # input channel k -> output channels 3k, 3k+1, 3k+2 (identity, dx, dy)
    y = lax.conv_general_dilated(
        x, kernel,
        window_strides=(1, 1), padding='SAME',
        dimension_numbers=('NHWC', 'HWIO', 'NHWC'),
        feature_group_count=self.channel_n)

    return y
