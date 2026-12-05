"""Shared helpers: MNIST loading, the same crop/resize/centre preprocessing the web page uses, and image perturbations."""
import gzip, pickle, numpy as np
from scipy import ndimage as ndi
import os
ROOT = os.environ.get('NC_ROOT', '.') + '/'
def load():
    with gzip.open(ROOT + 'data/mnist.pkl.gz', 'rb') as f: tr, va, te = pickle.load(f, encoding='latin1')
    return (tr[0].reshape(-1, 28, 28).astype(np.float32), tr[1]), (va[0].reshape(-1, 28, 28).astype(np.float32), va[1]), (te[0].reshape(-1, 28, 28).astype(np.float32), te[1])
def pool14(X): return X.reshape(-1, 14, 2, 14, 2).mean((2, 4)).reshape(-1, 196)
def preprocess(im, thr=.3):
    """bounding box of ink -> longer side 20 px -> centre of mass on a 28x28 field (mirrors the page; bilinear instead of exact area averaging)."""
    ys, xs = np.where(im > thr)
    if len(ys) == 0: return im
    c = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; h, w = c.shape; s = 20 / max(h, w)
    th, tw = max(1, round(h * s)), max(1, round(w * s)); c = ndi.zoom(c, (th / h, tw / w), order=1)
    m = c.max(); c = c / m if m > 0 else c; c = np.clip(c, 0, 1)
    tot = c.sum(); cy = (c * (np.arange(th)[:, None] + .5)).sum() / tot; cx = (c * (np.arange(tw)[None, :] + .5)).sum() / tot
    oy = int(min(max(round(14 - cy), 0), 28 - th)); ox = int(min(max(round(14 - cx), 0), 28 - tw))
    out = np.zeros((28, 28), np.float32); out[oy:oy + th, ox:ox + tw] = c[:28 - oy, :28 - ox][:th, :tw]; return out
def pre_all(X): return np.stack([preprocess(x) for x in X])
# ---- perturbations (applied to 28x28 test digits before preprocessing)
def p_shift(im, r): return ndi.shift(im, r.integers(-3, 4, 2), order=0)
def p_thick(im, r): return np.clip(ndi.grey_dilation(im, size=(3, 3)) * 1.0, 0, 1)
def p_thicker(im, r): return np.clip(ndi.grey_dilation(ndi.grey_dilation(im, size=(3, 3)), size=(3, 3)), 0, 1)
def p_thin(im, r): return ndi.grey_erosion(im, size=(2, 2))
def p_rot(im, r): return np.clip(ndi.rotate(im, r.choice([-15, 15]), reshape=False, order=1), 0, 1)
def p_shear(im, r):
    s = r.choice([-.3, .3]); return np.clip(ndi.affine_transform(im, [[1, 0], [s, 1]], offset=[0, -s * 14], order=1), 0, 1)
def p_scale(im, r):
    s = r.choice([.7, 1.3]); z = ndi.zoom(im, s, order=1); H = z.shape[0]
    if H >= 28: o = (H - 28) // 2; return z[o:o + 28, o:o + 28]
    p = (28 - H) // 2; return np.pad(z, ((p, 28 - H - p), (p, 28 - H - p)))
def p_noise(im, r): return np.clip(im + r.normal(0, .18, im.shape) * (r.random(im.shape) < .6), 0, 1).astype(np.float32)
PERTURBS = {'Clean MNIST': None, 'Shifted up to 3 px': p_shift, 'Thicker strokes': p_thick, 'Much thicker strokes': p_thicker, 'Thinner strokes': p_thin, 'Rotated 15°': p_rot, 'Slanted (shear 0.3)': p_shear, 'Scaled 0.7× or 1.3×': p_scale, 'Speckle noise': p_noise}
def aug(im, r, k=1.0):
    m = im
    if r.random() < .8: m = ndi.rotate(m, r.uniform(-12, 12) * k, reshape=False, order=1)
    if r.random() < .6:
        s = r.uniform(-.3, .3) * k; m = ndi.affine_transform(m, [[1, 0], [s, 1]], offset=[0, -s * 14], order=1)
    q = r.random()
    if q < .25 * k: m = ndi.grey_dilation(m, size=(3, 3))
    elif q < .35 * k: m = ndi.grey_dilation(ndi.grey_dilation(m, size=(3, 3)), size=(3, 3))
    elif q < .5 * k: m = ndi.grey_erosion(m, size=(2, 2))
    return preprocess(np.clip(m, 0, 1))
