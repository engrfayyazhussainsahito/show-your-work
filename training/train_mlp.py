import sys, time, numpy as np
from mnistlib import *
# usage: train_mlp.py NH EPOCHS SEED AUGK OUT.npz
NH, EP, SEED, K, OUT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
(tr, ytr), _, (te, yte) = load(); tr, ytr = tr[:50000], ytr[:50000]
r = np.random.default_rng(SEED); NI = 196
W1 = r.normal(0, np.sqrt(1 / NI), (NH, NI)).astype(np.float32); b1 = np.zeros(NH, np.float32); W2 = r.normal(0, np.sqrt(1 / NH), (10, NH)).astype(np.float32); b2 = np.zeros(10, np.float32)
Xte = pool14(te) * 2; Xte_pre = pool14(pre_all(te[:3000])) * 2
Xbase = pool14(pre_all(tr)) * 2 if K == 0 else None
best = (0, None); t0 = time.time()
for ep in range(EP):
    Xp = Xbase if K == 0 else pool14(np.stack([aug(x, r, K) for x in tr])) * 2
    Xp = Xp.astype(np.float32); idx = r.permutation(len(Xp)); B = 16; step = .05 * (.5 * (1 + np.cos(np.pi * ep / EP)) * .9 + .1)
    for s in range(0, len(idx), B):
        b = idx[s:s + B]; x = Xp[b]; y = ytr[b]; h = np.tanh(x @ W1.T + b1); z = h @ W2.T + b2; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True); p[np.arange(len(b)), y] -= 1; p /= len(b)
        dh = (p @ W2) * (1 - h * h); W2 -= step * (p.T @ h); b2 -= step * p.sum(0); W1 -= step * (dh.T @ x); b1 -= step * dh.sum(0)
    acc = ((np.tanh(Xte_pre @ W1.T + b1) @ W2.T + b2).argmax(1) == yte[:3000]).mean()   # select on preprocessed digits, never on the stress sets
    if acc >= best[0]: best = (acc, (W1.copy(), b1.copy(), W2.copy(), b2.copy()))
    print(ep, round(acc, 4), round(time.time() - t0), flush=True)
W1, b1, W2, b2 = best[1]; np.savez(OUT, W1=W1, b1=b1, W2=W2, b2=b2); print('saved', OUT, best[0])
