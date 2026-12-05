import sys, json, glob, time, numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from mnistlib import *
(_, _), _, (te, yte) = load()
rng0 = np.random.default_rng(123); sub = rng0.choice(len(te), 2000, replace=False); X0, y0 = te[sub], yte[sub]
ORDER = ['c1w','c1b','c2w','c2b','c3w','c3b','c4w','c4b','f1w','f1b','f2w','f2b']
cnns = []
for fn in sorted(glob.glob(ROOT + 'out/model_seed*.npz')):
    z = np.load(fn); cnns.append({k: z[k].astype(np.float16).astype(np.float32) for k in ORDER})
def conv(x, w, b): return np.einsum('nhwcij,ijco->nhwo', sliding_window_view(x, (3, 3), axis=(1, 2)), w, optimize=True) + b
def pool(x): n, h, w, c = x.shape; return x.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))
def cnn_fwd(m, x):
    x = (x - .1307) / .3081
    for a in ['c1', 'c2']: x = np.maximum(conv(x, m[a + 'w'], m[a + 'b']), 0)
    x = pool(x)
    for a in ['c3', 'c4']: x = np.maximum(conv(x, m[a + 'w'], m[a + 'b']), 0)
    x = pool(x).reshape(len(x), -1); x = np.maximum(x @ m['f1w'] + m['f1b'], 0); z = x @ m['f2w'] + m['f2b']; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def shift(x, dy, dx):
    out = np.zeros_like(x); H, W = x.shape[1:3]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy)); xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[:, yd, xd] = x[:, ys, xs]; return out
def cnn_probs(ms, X, tta):
    sh = [(0,0),(-1,0),(1,0),(0,-1),(0,1)] if tta else [(0,0)]; acc = 0; X = X[..., None]
    for m in ms:
        for dy, dx in sh: acc = acc + np.concatenate([cnn_fwd(m, shift(X, dy, dx)[i:i+250]) for i in range(0, len(X), 250)])
    return acc / (len(ms) * len(sh))
def mlp_pred(f, X):
    z = np.load(f); h = np.tanh(pool14(X) * 2 @ z['W1'].T + z['b1']); return (h @ z['W2'].T + z['b2']).argmax(1)
(trn, _), _, _ = load(); MED = float(np.median(pre_all(trn[:2000]).sum((1, 2))))
def normalise(im, tol=1.25, maxit=2):
    for _ in range(maxit):
        if im.sum() <= tol * MED: break
        er = ndi.grey_erosion(im, size=(2, 2)); m = er.max(); im = er / m if m > 0 else im
    return im
rows = []
for name, fn in PERTURBS.items():
    r = np.random.default_rng(7); Xp = X0 if fn is None else np.stack([np.asarray(fn(x, r), np.float32) for x in X0]); Xq = pre_all(Xp)
    row = {'name': name, 'mlpA': float((mlp_pred('mlpA.npz', Xq) == y0).mean()), 'mlpB': float((mlp_pred('mlpB.npz', Xq) == y0).mean()),
           'cnnE': float((cnn_probs(cnns, Xq, True).argmax(1) == y0).mean()), 'cnnN': float((cnn_probs(cnns, np.stack([normalise(x) for x in Xq]), True).argmax(1) == y0).mean())}
    rows.append(row); print(row, flush=True)
json.dump({'n': 2000, 'rows': rows}, open('stress_raw.json', 'w'))
