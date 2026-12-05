"""Evaluate trained models (float16 weights, numpy reference) and export payload.json for the web page."""
import sys, gzip, pickle, json, base64, glob
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import os
ROOT = os.environ.get('NC_ROOT', '.')
with gzip.open(f'{ROOT}/data/mnist.pkl.gz', 'rb') as f:
    tr, va, te = pickle.load(f, encoding='latin1')
Xte, yte = te[0].reshape(-1, 28, 28, 1).astype(np.float32), te[1]

ORDER = ['c1w', 'c1b', 'c2w', 'c2b', 'c3w', 'c3b', 'c4w', 'c4b', 'f1w', 'f1b', 'f2w', 'f2b']
files = sorted(glob.glob(f'{ROOT}/out/model_seed*.npz'))
print('models:', files)
models = []
for fn in files:
    z = np.load(fn)
    models.append({k: z[k].astype(np.float16).astype(np.float32) for k in ORDER})  # float16 round trip

def conv(x, w, b):
    win = sliding_window_view(x, (3, 3), axis=(1, 2))          # N,H-2,W-2,C,3,3
    return np.einsum('nhwcij,ijco->nhwo', win, w, optimize=True) + b

def pool(x):
    n, h, w, c = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))

def forward(m, x):
    x = (x - 0.1307) / 0.3081
    x = np.maximum(conv(x, m['c1w'], m['c1b']), 0)
    x = np.maximum(conv(x, m['c2w'], m['c2b']), 0)
    x = pool(x)
    x = np.maximum(conv(x, m['c3w'], m['c3b']), 0)
    x = np.maximum(conv(x, m['c4w'], m['c4b']), 0)
    x = pool(x).reshape(x.shape[0], -1)
    x = np.maximum(x @ m['f1w'] + m['f1b'], 0)
    z = x @ m['f2w'] + m['f2b']
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

def shift(x, dy, dx):
    out = np.zeros_like(x)
    H, W = x.shape[1:3]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[:, yd, xd] = x[:, ys, xs]
    return out

SHIFTS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]

def probs(ms, X, tta):
    sh = SHIFTS if tta else [(0, 0)]
    acc = 0
    for m in ms:
        for dy, dx in sh:
            xs = shift(X, dy, dx)
            acc = acc + np.concatenate([forward(m, xs[i:i + 500]) for i in range(0, len(xs), 500)])
    return acc / (len(ms) * len(sh))

res = {}
single = [(probs([m], Xte, False).argmax(1) == yte).mean() for m in models]
res['single_each'] = [float(a) for a in single]
res['single_mean'] = float(np.mean(single))
res['single_tta'] = float((probs([models[0]], Xte, True).argmax(1) == yte).mean())
res['ensemble'] = float((probs(models, Xte, False).argmax(1) == yte).mean())
P = probs(models, Xte, True)
res['ensemble_tta'] = float((P.argmax(1) == yte).mean())
pred = P.argmax(1)
print(json.dumps(res, indent=1))

cm = np.zeros((10, 10), int)
for t, p in zip(yte, pred): cm[t, p] += 1
per_class = [float(cm[i, i] / cm[i].sum()) for i in range(10)]
errors = int((pred != yte).sum())

# confidence calibration on the test set: accuracy above thresholds
conf = P.max(1)
cal = []
for th in [0.5, 0.7, 0.9, 0.95, 0.99]:
    mask = conf >= th
    cal.append({'threshold': th, 'coverage': float(mask.mean()), 'accuracy': float((pred[mask] == yte[mask]).mean())})
print(cal)

# sample digits: first two test images of each class
idx = []
for c in range(10):
    idx += list(np.where(yte == c)[0][:2])
samples = (Xte[idx, :, :, 0] * 255).round().astype(np.uint8)
sample_labels = [int(yte[i]) for i in idx]

# reference vectors for verifying the JS implementation
ref_idx = [int(idx[0]), int(idx[5]), int(idx[11]), int(idx[16])]
ref_in = (Xte[ref_idx, :, :, 0] * 255).round().astype(np.uint8)
refx = ref_in.astype(np.float32)[..., None] / 255.0
ref = {
    'inputs_b64': base64.b64encode(ref_in.tobytes()).decode(),
    'single_model0': [forward(models[0], refx[i:i+1])[0].tolist() for i in range(len(refx))],
    'ensemble_tta': probs(models, refx, True).tolist(),
    'ensemble': probs(models, refx, False).tolist(),
}

def pack(m):
    return base64.b64encode(b''.join(m[k].astype('<f2').tobytes() for k in ORDER)).decode()

shapes = {k: list(models[0][k].shape) for k in ORDER}
nparams = int(sum(np.prod(s) for s in shapes.values()))
payload = {
    'weights': [pack(m) for m in models],
    'order': ORDER, 'shapes': shapes, 'nparams': nparams,
    'samples_b64': base64.b64encode(samples.tobytes()).decode(),
    'sample_labels': sample_labels,
    'metrics': res, 'confusion': cm.tolist(), 'per_class': per_class,
    'test_errors': errors, 'calibration': cal,
    'ref': ref,
}
json.dump(payload, open(f'{ROOT}/out/payload.json', 'w'))
import os
print('params', nparams, 'payload bytes', os.path.getsize(f'{ROOT}/out/payload.json'), 'errors', errors)
