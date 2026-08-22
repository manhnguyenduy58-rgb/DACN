"""Stage A gate for mechanism A (adaptive loss): does it move what it claims to?

DFKM's adaptive loss exists to stop outliers from dragging the centroids: under
||g||^2 a point at 10x the typical distance contributes 100x, under ||g|| only
10x.  The registered prediction (MECHANISMS.md section A) was that delta = 0.1
would cut the outlier share of the center gradient by at least 20%.

It does not: 1.11x -> 1.10x.  The three blocks below are the argument for why,
and they run at initialisation on one batch, so the gate costs no sweep time.

  1. Outlier influence under `scale_norm='mean'`.  The injected outliers are real
     -- 76.9x further in raw d^2 -- yet every delta leaves the ratio at ~1.1.
  2. The same measurement under one shared scale, where locations keep their
     relative magnitude: 104.8x at delta -> inf, 9.8x at delta = 0.1.  The
     mechanism works; per-location normalisation had simply capped it first, and
     capped it harder (1.11x vs 9.8x).
  3. What delta still commands, next to m: 0.0023 of H(u)/logK against 0.3520,
     and inside the m interval G1.2 already swept flat -- so a delta sweep cannot
     report anything the m sweep did not.

Read together: adaptive loss is redundant with the normalisation the CNN port
already required, not too weak to matter.
"""
import numpy as np
import tensorflow as tf

from cnn_poolings.pooling_layers.dfkm_pooling import DFKMPooling

rs = np.random.RandomState(0)
B, H, W, C = 8, 16, 16, 32
K = 10
x = np.abs(rs.randn(B, H, W, C)).astype('float32')          # post-ReLU-like
oH, oW = H // 2, W // 2

mask = np.zeros((B, oH, oW), dtype='float32')
idx = rs.choice(B * oH * oW, size=int(0.01 * B * oH * oW), replace=False)
mask.reshape(-1)[idx] = 1.0

xo = x.copy()
for b, i, j in zip(*np.where(mask > 0)):
    xo[b, 2 * i:2 * i + 2, 2 * j:2 * j + 2, :] *= 10.0      # the outliers
xo = tf.constant(xo)
m = tf.constant(mask)[..., None]

centers0 = tf.constant((rs.randn(K, C) * 0.5).astype('float32'))


def probe(**kw):
    layer = DFKMPooling(num_clusters=K, pool_size=(2, 2), strides=(2, 2),
                        p_inits=list(np.geomspace(1, 4, K)), **kw)
    layer.build((B, H, W, C))
    layer.centers.assign(centers0)

    # Masking the loss, not the input, is what isolates the two populations: the
    # outliers stay in the batch either way, so the memberships and the shared
    # per-location statistics are identical across the two passes and only the
    # attribution changes.  Dividing by the location count makes the 1% and the
    # 99% comparable; the number to read is the RATIO between configurations,
    # since summing gradients over n locations cancels rather than accumulating
    # and the per-location figure is not an absolute magnitude.
    per_loc = {}
    for name, w in (('outlier', m), ('clean', 1.0 - m)):
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(layer(xo) * w)
        g = tape.gradient(loss, layer.centers)
        n = float(tf.reduce_sum(w).numpy())
        per_loc[name] = float(tf.norm(g).numpy()) / n

    # How far the outlier locations sit in RAW squared distance, before any
    # normalisation -- the check that the injected outliers are real.  If this is
    # ~1 the probe is measuring nothing and the ratios above mean nothing either.
    sq, _ = layer._distances(xo, 1e-6)
    sq_pool = tf.nn.avg_pool2d(sq, 2, 2, 'VALID')
    raw = tf.reduce_mean(sq_pool, axis=-1, keepdims=True)
    ratio_raw = (float(tf.reduce_sum(raw * m).numpy()) / float(tf.reduce_sum(m).numpy())) / \
                (float(tf.reduce_sum(raw * (1 - m)).numpy()) / float(tf.reduce_sum(1 - m).numpy()))

    u, _ = layer.memberships(xo)
    h = -tf.reduce_sum(u * tf.math.log(u + 1e-9), -1) / np.log(K)
    return per_loc, ratio_raw, float(tf.reduce_mean(h).numpy())


CONFIGS = [
    ('entropy plain  scale=mean', dict(membership_mode='entropy', scale_norm='mean')),
    ('entropy adapt  delta=0.1 ', dict(membership_mode='entropy',
                                       distance_mode='adaptive', delta=0.1)),
    ('entropy adapt  delta=1.0 ', dict(membership_mode='entropy',
                                       distance_mode='adaptive', delta=1.0)),
    ('entropy adapt  delta=10  ', dict(membership_mode='entropy',
                                       distance_mode='adaptive', delta=10.0)),
    ('entropy plain  scale=none', dict(membership_mode='entropy', scale_norm='none',
                                       lambda_init=1.0)),
    ('fcm     plain  m=2.0     ', dict(membership_mode='fcm', m=2.0)),
    ('fcm     adapt  delta=0.1 ', dict(membership_mode='fcm', m=2.0,
                                       distance_mode='adaptive', delta=0.1)),
]

hdr = '{:26s} {:>13s} {:>12s} {:>8s} {:>10s} {:>9s}'.format(
    'config', 'g/loc outlier', 'g/loc clean', 'ratio', 'd2 out/cln', 'H(u)/logK')
print(hdr)
print('-' * len(hdr))
for name, kw in CONFIGS:
    per_loc, ratio_raw, hu = probe(**kw)
    r = per_loc['outlier'] / max(per_loc['clean'], 1e-30)
    print('{:26s} {:13.3e} {:12.3e} {:8.2f} {:10.1f} {:9.4f}'.format(
        name, per_loc['outlier'], per_loc['clean'], r, ratio_raw, hu))


# ---------------------------------------------------------------------------
# Would a GLOBAL normalisation rescue the mechanism?
#
# Per-location normalisation sets mean_k(d~^2) = 1 at every location, so an
# outlier location is not far in normalised terms and phi has nothing to
# down-weight.  Normalising by one scale shared across locations keeps their
# relative magnitudes, which is the regime DFKM actually operates in.
# ---------------------------------------------------------------------------
class GlobalScale(DFKMPooling):
    def _adaptive(self, sq, eps):
        sq_n = sq / (tf.reduce_mean(sq) + eps)          # one scale for the batch
        delta = tf.cast(self.delta, sq.dtype)
        return (1.0 + delta) * sq_n / (tf.sqrt(sq_n) + delta)


def probe_global(delta):
    layer = GlobalScale(num_clusters=K, pool_size=(2, 2), strides=(2, 2),
                        p_inits=list(np.geomspace(1, 4, K)),
                        membership_mode='entropy', distance_mode='adaptive',
                        delta=delta)
    layer.build((B, H, W, C))
    layer.centers.assign(centers0)
    per_loc = {}
    for name, w in (('outlier', m), ('clean', 1.0 - m)):
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(layer(xo) * w)
        g = tape.gradient(loss, layer.centers)
        per_loc[name] = float(tf.norm(g).numpy()) / float(tf.reduce_sum(w).numpy())
    u, _ = layer.memberships(xo)
    h = -tf.reduce_sum(u * tf.math.log(u + 1e-9), -1) / np.log(K)
    return per_loc, float(tf.reduce_mean(h).numpy())


print()
print('global normalisation (relative location magnitudes preserved)')
print('-' * len(hdr))
for delta in (1e7, 10.0, 1.0, 0.1):
    per_loc, hu = probe_global(delta)
    r = per_loc['outlier'] / max(per_loc['clean'], 1e-30)
    tag = 'delta->inf (= plain)' if delta > 1e6 else 'delta={:g}'.format(delta)
    print('{:26s} {:13.3e} {:12.3e} {:8.2f} {:>10s} {:9.4f}'.format(
        'global ' + tag, per_loc['outlier'], per_loc['clean'], r, '76.9', hu))


# ---------------------------------------------------------------------------
# How much sharpness does delta actually command, next to m?
# G1.2 swept m and measured accuracy flat.  If delta moves H(u) over a slice of
# the range m already covered, a delta sweep cannot say anything new.
# ---------------------------------------------------------------------------
def entropy_of(**kw):
    layer = DFKMPooling(num_clusters=K, pool_size=(2, 2), strides=(2, 2),
                        p_inits=list(np.geomspace(1, 4, K)), **kw)
    layer.build((B, H, W, C))
    layer.centers.assign(centers0)
    u, _ = layer.memberships(tf.constant(x))          # clean batch
    h = -tf.reduce_sum(u * tf.math.log(u + 1e-9), -1) / np.log(K)
    return float(tf.reduce_mean(h).numpy())


print()
print('sharpness reach, same batch / same centers / K=10')
print('-' * 52)
hm = [(mm, entropy_of(membership_mode='fcm', m=mm))
      for mm in (1.1, 1.25, 1.5, 2.0, 3.0, 5.0)]
for mm, h in hm:
    print('  m     = {:<6g}  H(u)/logK = {:.4f}'.format(mm, h))
print('  -> m     spans {:.4f}'.format(max(h for _, h in hm) - min(h for _, h in hm)))

hd = [(d, entropy_of(membership_mode='entropy', distance_mode='adaptive', delta=d))
      for d in (0.1, 1.0, 10.0, 1e7)]
for d, h in hd:
    print('  delta = {:<6g}  H(u)/logK = {:.4f}'.format(d, h))
print('  -> delta spans {:.4f}'.format(max(h for _, h in hd) - min(h for _, h in hd)))
