const C = 16, W = 72, H = 72;
const FIRE_RATE = 0.5, ALIVE_THRESH = 0.1;
let PERC = C * 3, HIDDEN = 128;
const perc = new Float32Array(PERC);
const dxBuf = new Float32Array(C);
// 2d coord to 1d index and scale by number of channels
const idx = (x, y) => (y * W + x) * C;

// 3x3 Sobel, row-major
const SOBEL_X = [-1, 0, 1,  -2, 0, 2,  -1, 0, 1];
const SOBEL_Y = [-1, -2, -1,  0, 0, 0,  1, 2, 1];

let state, next, preAlive;
let w1, b1, w2, b2;
let running = true;

// setup
async function loadWeights() {
  const r = await fetch('weights.json');
  if (!r.ok) throw new Error('weights.json: ' + r.status);
  const j = await r.json();

  if (j.channel_n !== C)
    throw new Error('weights.json has channel_n=' + j.channel_n +
                    ' but this demo is built for C=' + C);

  HIDDEN = j.hidden_n;
  PERC = j.channel_n * 3;

  // Flatten the nested JSON arrays into Float32Arrays
  w1 = new Float32Array(PERC * HIDDEN);
  for (let i = 0; i < PERC; i++)
    for (let k = 0; k < HIDDEN; k++)
      w1[i * HIDDEN + k] = j.w1[i][k];

  w2 = new Float32Array(HIDDEN * C);
  for (let i = 0; i < HIDDEN; i++)
    for (let k = 0; k < C; k++)
      w2[i * C + k] = j.w2[i][k];

  b1 = Float32Array.from(j.b1);
  b2 = Float32Array.from(j.b2);
  console.log('weights: ' + j.source + '  ' + PERC + '->' + HIDDEN + '->' + C);
}

// simulation
// Fills the module-level perc with this cell's 48-value perception vector
function perceive(x, y) {
  perc.fill(0);                      // gradients accumulate with +=
  const base = idx(x, y);
  for (let c = 0; c < C; c++) perc[c * 3] = state[base + c];

  let k = 0;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++, k++) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;   // zero padding
      const wx = SOBEL_X[k] / 8, wy = SOBEL_Y[k] / 8;
      if (wx === 0 && wy === 0) continue;                     // center tap
      const nb = idx(nx, ny);
      for (let c = 0; c < C; c++) {
        const v = state[nb + c];
        perc[c * 3 + 1] += wx * v;
        perc[c * 3 + 2] += wy * v;
      }
    }
  }
}

function alive(buf, x, y) {
  for (let dy = -1; dy <= 1; dy++)
    for (let dx = -1; dx <= 1; dx++) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;   // zero padding
      if (buf[idx(nx, ny) + 3] > ALIVE_THRESH) return true;
    }
  return false;
}

// Two dense layers, fused: loop the hidden units and accumulate straight into
// the 16 outputs, so the 128 hidden values never need storing
function computeDx() {
  dxBuf.set(b2);
  for (let j = 0; j < HIDDEN; j++) {
    let h = b1[j];
    for (let i = 0; i < PERC; i++) h += perc[i] * w1[i * HIDDEN + j];
    if (h <= 0) continue;                    // relu, and skip dead units
    const off = j * C;
    for (let k = 0; k < C; k++) dxBuf[k] += h * w2[off + k];
  }
}

function step() {
  // pass 1: update
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const cell = y * W + x, base = cell * C;
      preAlive[cell] = alive(state, x, y) ? 1 : 0;

      if (Math.random() > FIRE_RATE) {
        for (let c = 0; c < C; c++) next[base + c] = state[base + c];
        continue;
      }
      perceive(x, y);
      computeDx();
      for (let c = 0; c < C; c++) next[base + c] = state[base + c] + dxBuf[c];
    }
  }

  // ---- pass 2: prune ----
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const cell = y * W + x, base = cell * C;
      if (!preAlive[cell] || !alive(next, x, y))
        for (let c = 0; c < C; c++) next[base + c] = 0;
    }
  }

  [state, next] = [next, state];              // swap
}


function render(ctx, img) {
  const d = img.data;
  for (let cell = 0; cell < W * H; cell++) {
    const base = cell * C, p = cell * 4;
    const a = Math.min(Math.max(state[base + 3], 0), 1);
    d[p    ] = 255 * (1 - a + state[base + 0]);
    d[p + 1] = 255 * (1 - a + state[base + 1]);
    d[p + 2] = 255 * (1 - a + state[base + 2]);
    d[p + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function damage(cx, cy, r) {
  const r2 = r * r;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const ddx = x - cx, ddy = y - cy;
      if (ddx * ddx + ddy * ddy <= r2) {
        const base = idx(x, y);
        for (let c = 0; c < C; c++) state[base + c] = 0;
      }
    }
}

function seed() {
  state.fill(0);
  next.fill(0);
  const base = idx(W >> 1, H >> 1);
  for (let c = 3; c < C; c++) state[base + c] = 1.0;   // alpha + 12 hidden
}

function loop() {
  if (running) step();
  render(ctx, img);
  requestAnimationFrame(loop);
}

let ctx, img;

async function main() {
  const canvas = document.getElementById('ca');
  ctx = canvas.getContext('2d');
  img = ctx.createImageData(W, H);        // once, then reuse the buffer

  state    = new Float32Array(W * H * C);
  next     = new Float32Array(W * H * C);
  preAlive = new Uint8Array(W * H);       // one per cell, not per channel

  await loadWeights();                    // must finish before the first step
  seed();

  canvas.addEventListener('click', e => {
    const r = canvas.getBoundingClientRect();
    const gx = Math.floor((e.clientX - r.left) / r.width  * W);
    const gy = Math.floor((e.clientY - r.top)  / r.height * H);
    damage(gx, gy, 8);
  });

  document.getElementById('playPause').addEventListener('click', ev => {
    running = !running;
    ev.target.textContent = running ? 'Pause' : 'Play';
  });
  document.getElementById('reset').addEventListener('click', seed);

  loop();
}
main();
