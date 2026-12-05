"""Train a small CNN on MNIST with JAX. Usage: python train.py SEED EPOCHS OUTDIR"""
import os, sys, gzip, pickle, time, json
import numpy as np
import jax, jax.numpy as jnp
import optax
from jax.scipy.ndimage import map_coordinates

SEED = int(sys.argv[1]); EPOCHS = int(sys.argv[2]); OUT = sys.argv[3]
DATA = os.path.join(os.environ.get('NC_ROOT', '.'), 'data', 'mnist.pkl.gz')
with gzip.open(DATA, 'rb') as f:
    tr, va, te = pickle.load(f, encoding='latin1')
Xtr, ytr = tr[0].reshape(-1, 28, 28, 1), tr[1]
Xva, yva = va[0].reshape(-1, 28, 28, 1), va[1]
Xte, yte = te[0].reshape(-1, 28, 28, 1), te[1]

# ---------------------------------------------------------------- model
def init_params(key):
    ks = jax.random.split(key, 6)
    def he(k, shape, fan_in):
        return jax.random.normal(k, shape) * np.sqrt(2.0 / fan_in)
    return {
        'c1w': he(ks[0], (3, 3, 1, 16), 9),   'c1b': jnp.zeros(16),
        'c2w': he(ks[1], (3, 3, 16, 16), 144), 'c2b': jnp.zeros(16),
        'c3w': he(ks[2], (3, 3, 16, 32), 144), 'c3b': jnp.zeros(32),
        'c4w': he(ks[3], (3, 3, 32, 32), 288), 'c4b': jnp.zeros(32),
        'f1w': he(ks[4], (512, 128), 512),     'f1b': jnp.zeros(128),
        'f2w': he(ks[5], (128, 10), 128),      'f2b': jnp.zeros(10),
    }

def conv(x, w, b):
    y = jax.lax.conv_general_dilated(x, w, (1, 1), 'VALID', dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
    return y + b

def pool(x):
    return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), 'VALID')

def forward(p, x, key=None, train=False):
    x = (x - 0.1307) / 0.3081
    x = jax.nn.relu(conv(x, p['c1w'], p['c1b']))
    x = jax.nn.relu(conv(x, p['c2w'], p['c2b']))
    x = pool(x)
    if train: x = x * jax.random.bernoulli(jax.random.fold_in(key, 1), 0.85, x.shape) / 0.85
    x = jax.nn.relu(conv(x, p['c3w'], p['c3b']))
    x = jax.nn.relu(conv(x, p['c4w'], p['c4b']))
    x = pool(x)
    if train: x = x * jax.random.bernoulli(jax.random.fold_in(key, 2), 0.8, x.shape) / 0.8
    x = x.reshape(x.shape[0], -1)
    x = jax.nn.relu(x @ p['f1w'] + p['f1b'])
    if train: x = x * jax.random.bernoulli(jax.random.fold_in(key, 3), 0.6, x.shape) / 0.6
    return x @ p['f2w'] + p['f2b']

# ---------------------------------------------------------------- augmentation
def augment_one(key, img):
    k = jax.random.split(key, 8)
    ang = jax.random.uniform(k[0], (), minval=-15, maxval=15) * jnp.pi / 180
    sx = jax.random.uniform(k[1], (), minval=0.85, maxval=1.15)
    sy = jax.random.uniform(k[2], (), minval=0.85, maxval=1.15)
    sh = jax.random.uniform(k[3], (), minval=-0.2, maxval=0.2)
    tx = jax.random.uniform(k[4], (), minval=-2.5, maxval=2.5)
    ty = jax.random.uniform(k[5], (), minval=-2.5, maxval=2.5)
    c, s = jnp.cos(ang), jnp.sin(ang)
    A = jnp.array([[c, -s], [s, c]]) @ jnp.array([[1, sh], [0, 1]]) @ jnp.diag(jnp.array([1 / sy, 1 / sx]))
    ys, xs = jnp.meshgrid(jnp.arange(28.0), jnp.arange(28.0), indexing='ij')
    coords = jnp.stack([ys.ravel() - 13.5, xs.ravel() - 13.5])
    src = A @ coords + 13.5 + jnp.array([[ty], [tx]])
    out = map_coordinates(img[..., 0], [src[0], src[1]], order=1, mode='constant', cval=0.0).reshape(28, 28)
    # stroke thickness: thicken (blur+gain) or thin (gamma)
    mode = jax.random.uniform(k[6], ())
    pad = jnp.pad(out, 1)
    blur = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:] + 4 * pad[1:-1, 1:-1]) / 8.0
    gain = jax.random.uniform(k[7], (), minval=1.3, maxval=2.2)
    thick = jnp.clip(blur * gain, 0, 1)
    gamma = jax.random.uniform(k[7], (), minval=1.3, maxval=2.0)
    thin = out ** gamma
    out = jnp.where(mode < 0.25, thick, jnp.where(mode < 0.45, thin, out))
    return out[..., None]

augment = jax.vmap(augment_one)

# ---------------------------------------------------------------- training
key = jax.random.PRNGKey(SEED)
params = init_params(key)
BATCH = 128
steps_per_epoch = len(Xtr) // BATCH
sched = optax.cosine_decay_schedule(2e-3, EPOCHS * steps_per_epoch, alpha=0.01)
opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(sched, weight_decay=1e-4))
opt_state = opt.init(params)

def loss_fn(p, x, y, k):
    logits = forward(p, x, k, train=True)
    onehot = jax.nn.one_hot(y, 10)
    smooth = onehot * 0.95 + 0.005
    return optax.softmax_cross_entropy(logits, smooth).mean()

@jax.jit
def step(p, st, x, y, k):
    k1, k2 = jax.random.split(k)
    x = augment(jax.random.split(k1, x.shape[0]), x)
    l, g = jax.value_and_grad(loss_fn)(p, x, y, k2)
    up, st = opt.update(g, st, p)
    return optax.apply_updates(p, up), st, l

@jax.jit
def predict(p, x):
    return jax.nn.softmax(forward(p, x))

def evaluate(p, X, y):
    probs = np.concatenate([np.array(predict(p, X[i:i + 1000])) for i in range(0, len(X), 1000)])
    return (probs.argmax(1) == y).mean(), probs

Xtr_j, ytr_j = jnp.array(Xtr), jnp.array(ytr)
best, best_p = 0, None
t0 = time.time()
rng = np.random.default_rng(SEED)
for ep in range(EPOCHS):
    perm = rng.permutation(len(Xtr))
    tot = 0.0
    for i in range(steps_per_epoch):
        idx = perm[i * BATCH:(i + 1) * BATCH]
        key, sk = jax.random.split(key)
        params, opt_state, l = step(params, opt_state, Xtr_j[idx], ytr_j[idx], sk)
        tot += float(l)
    va_acc, _ = evaluate(params, Xva, yva)
    print(f'epoch {ep + 1}/{EPOCHS} loss {tot / steps_per_epoch:.4f} val_acc {va_acc:.4f} t={time.time() - t0:.0f}s', flush=True)
    if va_acc >= best:
        best, best_p = va_acc, jax.tree_util.tree_map(np.array, params)

te_acc, te_probs = evaluate(best_p, Xte, yte)
print('best val', best, 'test acc', te_acc)
np.savez(f'{OUT}/model_seed{SEED}.npz', **best_p)
np.save(f'{OUT}/test_probs_seed{SEED}.npy', te_probs)
