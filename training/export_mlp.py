"""Exports the visible network (weights, embedded training subset, metrics, failure gallery) to out/net.json."""
import json, base64, numpy as np
src = open('stress.py').read().split("(trn, _), _, _ = load()")[0]
exec(src)                                    # loads data + CNN reference forward (cnn_probs, mlp_pred, ...)
(trn, ytrn), _, _ = load(); trn, ytrn = trn[:50000], ytrn[:50000]
MED = float(np.median(pre_all(trn[:2000]).sum((1, 2))))
def normalise(im, tol=1.25, maxit=2):
    for _ in range(maxit):
        if im.sum() <= tol * MED: break
        er = ndi.grey_erosion(im, size=(2, 2)); m = er.max(); im = er / m if m > 0 else im
    return im
z = np.load('mlpB.npz'); W1, b1, W2, b2 = z['W1'], z['b1'], z['W2'], z['b2']; NH = W1.shape[0]
Xte = pre_all(te); Xin = pool14(Xte) * 2
def mlp_probs(X): h = np.tanh(X @ W1.T + b1); zz = h @ W2.T + b2; zz -= zz.max(1, keepdims=True); e = np.exp(zz); return e / e.sum(1, keepdims=True)
pm = mlp_probs(Xin); mpred = pm.argmax(1); macc = float((mpred == yte).mean())
pc = cnn_probs(cnns, Xte, True); cpred = pc.argmax(1); cacc = float((cpred == yte).mean())
pn = cnn_probs(cnns, np.stack([normalise(x) for x in Xte]), True); nacc = float((pn.argmax(1) == yte).mean())
print('mlp', macc, 'cnn', cacc, 'cnn+norm', nacc, flush=True)
def cm(pred): m = np.zeros((10, 10), int); [m.__setitem__((t, p), m[t, p] + 1) for t, p in zip(yte, pred)]; return m
mcm = cm(mpred); per = [float(mcm[i, i] / mcm[i].sum()) for i in range(10)]
# embedded training / test subsets, preprocessed exactly like drawings, 14x14, uint8, zero-run encoded
def rle(b):
    out = bytearray(); i = 0
    while i < len(b):
        if b[i] == 0:
            j = i
            while j < len(b) and b[j] == 0 and j - i < 255: j += 1
            out += bytes([0, j - i]); i = j
        else: out.append(b[i]); i += 1
    return base64.b64encode(bytes(out)).decode()
rs = np.random.default_rng(5); NTR, NTE = 4000, 1000
itr = rs.choice(len(trn), NTR, replace=False); ite = rs.choice(len(te), NTE, replace=False)
Ptr = np.round(pool14(pre_all(trn[itr])) * 255).astype(np.uint8); Pte = np.round(pool14(Xte[ite]) * 255).astype(np.uint8)
# failure gallery
conf_c = pc.max(1); conf_m = pm.max(1)
errs = np.where(cpred != yte)[0]; errs = errs[np.argsort(-conf_c[errs])][:24]
mo = np.where((mpred != yte) & (cpred == yte))[0]; mo = mo[np.random.default_rng(9).permutation(len(mo))[:12]]
gal = [{'i': int(i), 'y': int(yte[i]), 'cnn': int(cpred[i]), 'cc': float(conf_c[i]), 'mlp': int(mpred[i]), 'mc': float(conf_m[i]), 'kind': 'cnn'} for i in errs] + [{'i': int(i), 'y': int(yte[i]), 'cnn': int(cpred[i]), 'cc': float(conf_c[i]), 'mlp': int(mpred[i]), 'mc': float(conf_m[i]), 'kind': 'mlp'} for i in mo]
imgs = np.stack([np.round(Xte[g['i']] * 255).astype(np.uint8) for g in gal])
for g in gal: g.pop('i')
r4 = lambda A: [round(float(v), 4) for v in np.asarray(A).ravel()]
stress = json.load(open('stress_raw.json'))
out = {'ni': 196, 'nh': NH, 'no': 10, 'gain': 2, 'ntr': NTR, 'nte': NTE,
       'train': rle(Ptr.tobytes()), 'ytr': base64.b64encode(ytrn[itr].astype(np.uint8).tobytes()).decode(), 'test': rle(Pte.tobytes()), 'yte': base64.b64encode(yte[ite].astype(np.uint8).tobytes()).decode(),
       'pre': {'W1': r4(W1), 'b1': r4(b1), 'W2': r4(W2), 'b2': r4(b2)},
       'metrics': {'mlp_acc': macc, 'cnn_acc': cacc, 'cnn_norm_acc': nacc, 'per_class': per, 'confusion': mcm.tolist(), 'nparams': int(W1.size + b1.size + W2.size + b2.size), 'median_mass': MED, 'epochs': 14},
       'stress': stress, 'gallery': gal, 'gallery_imgs': base64.b64encode(imgs.tobytes()).decode(),
       'ref': {'x': r4(Xin[:3]), 'p': r4(pm[:3]), 'img': base64.b64encode(np.round(Xte[:3] * 255).astype(np.uint8).tobytes()).decode()}}
json.dump(out, open('net.json', 'w')); import os; print('net.json bytes', os.path.getsize('net.json'), 'train rle b64', len(out['train']), 'gallery', len(gal))
