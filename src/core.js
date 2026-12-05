/* Neural Canvas core: model decoding, CNN inference, digit extraction. No DOM access. */
const NC = (function () {
  const ORDER = ['c1w', 'c1b', 'c2w', 'c2b', 'c3w', 'c3b', 'c4w', 'c4b', 'f1w', 'f1b', 'f2w', 'f2b'];
  const SHAPES = {
    c1w: [3, 3, 1, 16], c1b: [16], c2w: [3, 3, 16, 16], c2b: [16],
    c3w: [3, 3, 16, 32], c3b: [32], c4w: [3, 3, 32, 32], c4b: [32],
    f1w: [512, 128], f1b: [128], f2w: [128, 10], f2b: [10]
  };
  const MEAN = 0.1307, STD = 0.3081;
  const SHIFTS = [[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]];

  function half(h) {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  function b64ToBytes(b64) {
    if (typeof atob === 'function') {
      const s = atob(b64), u = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
      return u;
    }
    return new Uint8Array(Buffer.from(b64, 'base64'));
  }
  function decodeModel(b64) {
    const u = b64ToBytes(b64), dv = new DataView(u.buffer, u.byteOffset, u.byteLength);
    let off = 0; const m = {};
    for (const k of ORDER) {
      const n = SHAPES[k].reduce((a, b) => a * b, 1), arr = new Float32Array(n);
      for (let i = 0; i < n; i++) { arr[i] = half(dv.getUint16(off, true)); off += 2; }
      m[k] = arr;
    }
    return m;
  }

  // valid 3x3 convolution + bias + ReLU. x is HxWxC, w is [3,3,C,O], returns (H-2)x(W-2)xO
  function conv(x, H, W, C, w, b, O) {
    const Ho = H - 2, Wo = W - 2, out = new Float32Array(Ho * Wo * O);
    for (let y = 0; y < Ho; y++) {
      for (let xx = 0; xx < Wo; xx++) {
        const ob = (y * Wo + xx) * O;
        for (let o = 0; o < O; o++) out[ob + o] = b[o];
        for (let ky = 0; ky < 3; ky++) {
          for (let kx = 0; kx < 3; kx++) {
            const ib = ((y + ky) * W + (xx + kx)) * C, wb = (ky * 3 + kx) * C * O;
            for (let c = 0; c < C; c++) {
              const v = x[ib + c];
              if (v === 0) continue;
              const wo = wb + c * O;
              for (let o = 0; o < O; o++) out[ob + o] += v * w[wo + o];
            }
          }
        }
        for (let o = 0; o < O; o++) if (out[ob + o] < 0) out[ob + o] = 0;
      }
    }
    return out;
  }
  function pool(x, H, W, C) {
    const Ho = H >> 1, Wo = W >> 1, out = new Float32Array(Ho * Wo * C);
    for (let y = 0; y < Ho; y++) for (let xx = 0; xx < Wo; xx++) for (let c = 0; c < C; c++) {
      const i00 = ((2 * y) * W + 2 * xx) * C + c, i01 = i00 + C, i10 = i00 + W * C, i11 = i10 + C;
      out[(y * Wo + xx) * C + c] = Math.max(x[i00], x[i01], x[i10], x[i11]);
    }
    return out;
  }
  function dense(x, w, b, I, O, relu) {
    const out = new Float32Array(O);
    for (let o = 0; o < O; o++) out[o] = b[o];
    for (let i = 0; i < I; i++) {
      const v = x[i];
      if (v === 0) continue;
      const wb = i * O;
      for (let o = 0; o < O; o++) out[o] += v * w[wb + o];
    }
    if (relu) for (let o = 0; o < O; o++) if (out[o] < 0) out[o] = 0;
    return out;
  }
  function softmax(z) {
    let mx = -Infinity; for (const v of z) if (v > mx) mx = v;
    const e = Array.from(z, v => Math.exp(v - mx)); let s = 0; for (const v of e) s += v;
    return e.map(v => v / s);
  }
  // img: Float32Array(784), values 0..1. Returns probabilities and, optionally, every layer's activations.
  function forward(m, img, keep) {
    const T = keep ? [performance.now()] : null, lap = () => { if (T) T.push(performance.now()); };
    const x = new Float32Array(784);
    for (let i = 0; i < 784; i++) x[i] = (img[i] - MEAN) / STD;
    const a1 = conv(x, 28, 28, 1, m.c1w, m.c1b, 16); lap();
    const a2 = conv(a1, 26, 26, 16, m.c2w, m.c2b, 16); lap();
    const p1 = pool(a2, 24, 24, 16); lap();
    const a3 = conv(p1, 12, 12, 16, m.c3w, m.c3b, 32); lap();
    const a4 = conv(a3, 10, 10, 32, m.c4w, m.c4b, 32); lap();
    const p2 = pool(a4, 8, 8, 32); lap();
    const h = dense(p2, m.f1w, m.f1b, 512, 128, true); lap();
    const logits = dense(h, m.f2w, m.f2b, 128, 10, false);
    const out = { probs: softmax(logits), logits: Array.from(logits) }; lap();
    if (keep) {
      out.acts = { input: img, a1, a2, p1, a3, a4, p2, h };
      out.times = {}; ['a1', 'a2', 'p1', 'a3', 'a4', 'p2', 'h', 'out'].forEach((k, i) => out.times[k] = T[i + 1] - T[i]);
    }
    return out;
  }
  function shiftImg(img, dy, dx) {
    if (!dy && !dx) return img;
    const out = new Float32Array(784);
    for (let y = 0; y < 28; y++) {
      const ny = y + dy; if (ny < 0 || ny > 27) continue;
      for (let x = 0; x < 28; x++) { const nx = x + dx; if (nx < 0 || nx > 27) continue; out[ny * 28 + nx] = img[y * 28 + x]; }
    }
    return out;
  }
  // Average of every network in `models` over every shifted copy when tta is true.
  function predict(models, img, tta) {
    const shifts = tta ? SHIFTS : [[0, 0]], acc = new Array(10).fill(0);
    for (const m of models) for (const [dy, dx] of shifts) {
      const p = forward(m, shiftImg(img, dy, dx), false).probs;
      for (let k = 0; k < 10; k++) acc[k] += p[k];
    }
    const n = models.length * shifts.length;
    return acc.map(v => v / n);
  }

  // ---------------------------------------------------------------- finding the digits
  // a: Float32Array(W*H) ink coverage 0..1. Returns bounding box [x0,y0,x1,y1) or null.
  function inkBBox(a, W, H, region, thr) {
    let [rx0, ry0, rx1, ry1] = region || [0, 0, W, H];
    let x0 = W, y0 = H, x1 = -1, y1 = -1, area = 0, mass = 0;
    for (let y = ry0; y < ry1; y++) for (let x = rx0; x < rx1; x++) {
      const v = a[y * W + x];
      if (v > thr) {
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        area++; mass += v;
      }
    }
    if (x1 < 0) return null;
    return { x0, y0, x1: x1 + 1, y1: y1 + 1, area, mass };
  }
  // Splits the ink into digits left to right wherever empty columns are at least `gap` px wide.
  function segment(a, W, H, gap, thr, minArea) {
    const col = new Uint8Array(W);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (a[y * W + x] > thr) col[x] = 1;
    const runs = []; let start = -1, last = -1;
    for (let x = 0; x < W; x++) {
      if (col[x]) { if (start < 0) start = x; else if (x - last > gap) { runs.push([start, last + 1]); start = x; } last = x; }
    }
    if (start >= 0) runs.push([start, last + 1]);
    const boxes = [];
    for (const [x0, x1] of runs) {
      const b = inkBBox(a, W, H, [x0, 0, x1, H], thr);
      if (b && b.area >= minArea) boxes.push(b);
    }
    return boxes;
  }
  // Exact area-average resize of the box so its longer side is `target` px, scaled to full intensity.
  function cropResize(a, W, box, target) {
    const w = box.x1 - box.x0, h = box.y1 - box.y0, s = target / Math.max(w, h);
    const tw = Math.max(1, Math.round(w * s)), th = Math.max(1, Math.round(h * s));
    const img = new Float32Array(tw * th);
    for (let ty = 0; ty < th; ty++) {
      const sy0 = ty * h / th, sy1 = (ty + 1) * h / th;
      for (let tx = 0; tx < tw; tx++) {
        const sx0 = tx * w / tw, sx1 = (tx + 1) * w / tw;
        let sum = 0;
        for (let iy = Math.floor(sy0); iy < Math.ceil(sy1); iy++) {
          const wy = Math.min(iy + 1, sy1) - Math.max(iy, sy0), row = (box.y0 + iy) * W + box.x0;
          for (let ix = Math.floor(sx0); ix < Math.ceil(sx1); ix++) {
            sum += a[row + ix] * wy * (Math.min(ix + 1, sx1) - Math.max(ix, sx0));
          }
        }
        img[ty * tw + tx] = sum / ((sx1 - sx0) * (sy1 - sy0));
      }
    }
    let mx = 0; for (const v of img) if (v > mx) mx = v;
    if (mx > 0) for (let i = 0; i < img.length; i++) img[i] = Math.min(1, img[i] / mx);
    return { img, tw, th };
  }
  // Places the resized digit on a 28x28 field so its centre of mass sits at the middle, as in MNIST.
  function centre28(res) {
    const { img, tw, th } = res;
    let sum = 0, cy = 0, cx = 0;
    for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) { const v = img[y * tw + x]; sum += v; cy += v * (y + 0.5); cx += v * (x + 0.5); }
    cy = sum ? cy / sum : th / 2; cx = sum ? cx / sum : tw / 2;
    const oy = Math.min(Math.max(Math.round(14 - cy), 0), 28 - th), ox = Math.min(Math.max(Math.round(14 - cx), 0), 28 - tw);
    const out = new Float32Array(784);
    for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) out[(y + oy) * 28 + x + ox] = img[y * tw + x];
    return { img28: out, offset: [ox, oy] };
  }
  // Pen widths differ from MNIST's. If the digit holds much more ink than a typical MNIST digit, thin it with a 2x2 minimum
  // filter (at most twice) and restore full intensity. Only the CNN gets this version; measured in the Tested section.
  const MNIST_MASS = 99.1, THICK_TOL = 1.25;
  function thin(img) {
    let cur = img;
    for (let it = 0; it < 2; it++) {
      let mass = 0; for (let i = 0; i < 784; i++) mass += cur[i];
      if (mass <= THICK_TOL * MNIST_MASS) break;
      const er = new Float32Array(784); let mx = 0;
      for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
        const v = Math.min(cur[y * 28 + x], x ? cur[y * 28 + x - 1] : 0, y ? cur[(y - 1) * 28 + x] : 0, x && y ? cur[(y - 1) * 28 + x - 1] : 0);
        er[y * 28 + x] = v; if (v > mx) mx = v;
      }
      if (mx <= 0) break;
      for (let i = 0; i < 784; i++) er[i] /= mx;
      cur = er;
    }
    return cur;
  }
  function prepare(a, W, box) {
    const res = cropResize(a, W, box, 20), c = centre28(res);
    const w = box.x1 - box.x0, h = box.y1 - box.y0;
    return { img28: c.img28, cimg: thin(c.img28), small: res, offset: c.offset, box, density: box.area / (w * h), size: [w, h] };
  }
  // Summary of a probability vector.
  function summarize(p) {
    const order = p.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]);
    let ent = 0; for (const v of p) if (v > 1e-12) ent -= v * Math.log(v);
    return { digit: order[0][1], conf: order[0][0], second: order[1][1], secondConf: order[1][0], margin: order[0][0] - order[1][0], entropy: ent / Math.log(10), ranked: order };
  }

  return { ORDER, SHAPES, SHIFTS, decodeModel, forward, predict, shiftImg, inkBBox, segment, cropResize, centre28, thin, prepare, summarize };
})();
if (typeof module !== 'undefined') module.exports = NC;
