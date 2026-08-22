"""
Invariant tests for DFKMPooling (DFKM_POOLING_PLAN.md section 8.1).

PROMPT.md section 5d requires a new mechanism to come with tests for its own
invariants, and requires those tests to be shown failing on the code that came
before.  Four of them carry that evidence inline, against `Fzooling` or against
the layer's own 'fcm' mode, because "the old code" for a membership rule is the
old membership rule:

  test 4  entropy_raw_is_not_scale_invariant     -- the hazard, asserted not hoped
  test 5  entropy_normalised_restores_invariance -- and fails for scale_norm='none'
  test 9  fcm_saturates_..._at_small_m           -- fails for Fzooling/'fcm' at m=1.05
  test 13 aux_loss_feeds_centers_gradient        -- fails without the aux loss

    python -m cnn_poolings.pooling_layers.test_dfkm_pooling
"""
import os
import tempfile

import numpy as np
import tensorflow as tf

from .dfkm_pooling import DFKMPooling
from .fzooling import Fzooling

SPREAD_P = [1.0, 2.0, 4.0]      # p_map only moves if the p_k differ


def _x(shape=(2, 4, 4, 3), seed=7, lo=0.05, hi=2.0):
    tf.keras.utils.set_random_seed(seed)
    return tf.random.uniform(shape, minval=lo, maxval=hi)


def _built(x=None, **kwargs):
    layer = DFKMPooling(num_clusters=3, pool_size=(2, 2), **kwargs)
    layer(x if x is not None else _x())
    return layer


# ---------------------------------------------------------------- 1
def test_fcm_mode_matches_fzooling_exactly():
    """Regression lock: mode 'fcm' must be the paper's layer, to the last bit."""
    x = _x()
    fixed = Fzooling(num_clusters=3, pool_size=(2, 2), fzool_type='wavgf', m=2.0)
    dfkm = DFKMPooling(num_clusters=3, pool_size=(2, 2), fzool_type='wavgf',
                       membership_mode='fcm', m=2.0)
    fixed(x)
    dfkm(x)
    dfkm.centers.assign(fixed.centers)
    dfkm.p_raw.assign(fixed.p_raw)

    np.testing.assert_allclose(dfkm(x).numpy(), fixed(x).numpy(), rtol=1e-6, atol=1e-7)

    # and for Mmax (Eq. 7), whose argmax router is a different code path
    fixed_max = Fzooling(num_clusters=3, pool_size=(2, 2), fzool_type='maxf', m=2.0)
    dfkm_max = DFKMPooling(num_clusters=3, pool_size=(2, 2), fzool_type='maxf',
                           membership_mode='fcm', m=2.0)
    fixed_max(x)
    dfkm_max(x)
    dfkm_max.centers.assign(fixed_max.centers)
    dfkm_max.p_raw.assign(fixed_max.p_raw)
    np.testing.assert_allclose(dfkm_max(x).numpy(), fixed_max(x).numpy(),
                               rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------- 2
def test_memberships_sum_to_one():
    x = _x()
    for mode in ('fcm', 'entropy'):
        for scale_norm in ('none', 'mean'):
            layer = _built(x, membership_mode=mode, scale_norm=scale_norm)
            u = layer.memberships(x)[0].numpy()
            np.testing.assert_allclose(u.sum(axis=-1), 1.0, atol=1e-5)
            assert u.min() >= 0.0 and u.max() <= 1.0, (u.min(), u.max())


# ---------------------------------------------------------------- 3
def test_fcm_is_scale_invariant():
    """softmax(-q log d): a global alpha shifts every logit equally and cancels."""
    x = _x()
    layer = _built(x, membership_mode='fcm', m=2.0)
    u1 = layer.memberships(x)[0].numpy()
    layer.centers.assign(layer.centers * 5.0)
    u2 = layer.memberships(x * 5.0)[0].numpy()
    np.testing.assert_allclose(u1, u2, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- 4
def test_entropy_raw_is_not_scale_invariant():
    """
    The hazard of section 2 of the plan, recorded as a test rather than a warning.

    DFKM as published puts d^2 straight into the temperature, so scaling the
    activations by alpha scales the softmax argument by alpha^2.  Inside a CNN the
    activation scale drifts by layer and by epoch, which means a fixed lambda
    silently re-tunes the memberships.  This test asserts the drift EXISTS, so
    that nobody reports scale_norm='none' as if it were safe.
    """
    x = _x()
    layer = _built(x, membership_mode='entropy', scale_norm='none', lambda_init=1.0)
    u1 = layer.memberships(x)[0].numpy()
    layer.centers.assign(layer.centers * 5.0)
    u2 = layer.memberships(x * 5.0)[0].numpy()
    drift = np.abs(u1 - u2).max()
    assert drift > 1e-2, f'expected raw-distance memberships to move with scale, got {drift}'


# ---------------------------------------------------------------- 5
def test_entropy_normalised_restores_invariance():
    """scale_norm='mean' -- and the same check fails for 'none' (test 4)."""
    x = _x()
    layer = _built(x, membership_mode='entropy', scale_norm='mean', lambda_init=1.0)
    u1 = layer.memberships(x)[0].numpy()
    layer.centers.assign(layer.centers * 5.0)
    u2 = layer.memberships(x * 5.0)[0].numpy()
    np.testing.assert_allclose(u1, u2, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- 6
def test_permutation_invariance():
    """
    FCM clusters carry no order, so permuting (c_k, p_k) together must be a no-op.

    This was a P0 defect in adaptive_k_v2: its mask gated cluster INDICES while
    the centers were shuffled, so the strongest cluster could be deleted for
    holding a high index.
    """
    x = _x()
    perm = np.array([2, 0, 1])
    for mode in ('fcm', 'entropy'):
        base = _built(x, membership_mode=mode, p_inits=SPREAD_P)
        permuted = _built(x, membership_mode=mode,
                          p_inits=[SPREAD_P[i] for i in perm])
        permuted.centers.assign(tf.gather(base.centers, perm))
        permuted.p_raw.assign(tf.gather(base.p_raw, perm))
        np.testing.assert_allclose(permuted(x).numpy(), base(x).numpy(),
                                   rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- 7
def test_forward_backward_finite_at_a_center():
    """A pixel sitting exactly on a center: d = 0, and nothing may become NaN."""
    for mode in ('fcm', 'entropy'):
        layer = DFKMPooling(num_clusters=3, pool_size=(2, 2), membership_mode=mode,
                            p_inits=SPREAD_P, scale_norm='mean')
        x = tf.Variable(tf.fill((1, 2, 2, 1), 1.0))
        layer(x)
        layer.centers.assign(np.array([[1.0], [2.0], [3.0]], dtype=np.float32))

        with tf.GradientTape() as tape:
            out = layer(x, training=True)
            loss = tf.reduce_sum(out)
        grads = tape.gradient(loss, [x] + layer.trainable_variables)

        assert np.isfinite(out.numpy()).all(), mode
        for g in grads:
            if g is not None:
                assert np.isfinite(g.numpy()).all(), mode


# ---------------------------------------------------------------- 8
def test_finite_at_lambda_clamps():
    """Both ends of [lambda_min, lambda_max] must stay finite, forward and back."""
    x = _x()
    for lam in (1e-3, 1e3):
        layer = DFKMPooling(num_clusters=3, pool_size=(2, 2),
                            membership_mode='entropy', scale_norm='mean',
                            p_inits=SPREAD_P, lambda_init=lam)
        layer(x)
        with tf.GradientTape() as tape:
            out = layer(x, training=True)
            loss = tf.reduce_mean(tf.square(out))
        grads = tape.gradient(loss, layer.trainable_variables)
        assert np.isfinite(out.numpy()).all(), lam
        for g in grads:
            assert g is None or np.isfinite(g.numpy()).all(), lam
        u = layer.memberships(x)[0].numpy()
        np.testing.assert_allclose(u.sum(-1), 1.0, atol=1e-5)


# ---------------------------------------------------------------- 9
def test_fcm_membership_saturates_and_is_ill_conditioned_at_small_m():
    """
    Problem V2 of the plan, made measurable -- with one prediction corrected.

    As m -> 1 the sharpness q = 2/(m-1) blows up and the memberships collapse onto
    one-hot: measured H/log K = 0.085 at m = 1.05 against 0.793 at m = 2 (fixed
    centers, K = 3).  That part of the plan holds.

    What does NOT hold is the plan's guess that the center gradient dies with it.
    Measured on this bench the norm moves the other way -- 2.83e-1 at m = 1.05
    versus 1.10e-1 at m = 2, decreasing monotonically in m -- because a sharper
    softmax has larger local derivatives at the cluster boundaries even while it
    saturates away from them.  Gradient starvation belongs to LARGE m (3.45e-2 at
    m = 5), not small.  The numbers are printed rather than asserted in that
    direction, and section 8.3's grad-centers threshold has to be read the same way.

    The invariant actually worth locking is conditioning, which is what V2 claims:
    dq/dm = -2/(m-1)^2, so near the pole a 1% change in the knob rewrites the
    memberships.  A 1% step in m at m = 1.05 moves u by 4.3e-2, a 1% step in
    lambda at 1.0 by 2.7e-3 -- a 15x difference in how hard the knob is to set.
    """
    x = _x(shape=(4, 4, 4, 3))
    centers = np.array([[0.3, 0.4, 0.5], [0.8, 0.9, 1.0], [1.5, 1.6, 1.7]],
                       dtype=np.float32)

    def probe(**kw):
        layer = DFKMPooling(num_clusters=3, pool_size=(2, 2), p_inits=SPREAD_P, **kw)
        layer(x)
        layer.centers.assign(centers)     # random centers make this test noisy
        u = layer.memberships(x)[0]
        h = float(tf.reduce_mean(-tf.reduce_sum(u * tf.math.log(u + 1e-6), -1)).numpy())
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(layer(x, training=True)))
        g = tape.gradient(loss, layer.centers)
        return u.numpy(), h / np.log(3), float(tf.norm(g).numpy())

    u_sharp, h_sharp, grad_sharp = probe(membership_mode='fcm', m=1.05)
    _, h_soft, grad_soft = probe(membership_mode='fcm', m=2.0)
    _, h_flat, grad_flat = probe(membership_mode='fcm', m=5.0)
    u_ent, h_ent, grad_ent = probe(membership_mode='entropy', scale_norm='mean',
                                   lambda_init=1.0)

    # (a) the pole saturates the memberships
    assert h_sharp < 0.2, f'm=1.05 should be near one-hot, H/logK={h_sharp}'
    assert h_sharp < 0.3 * h_soft, (h_sharp, h_soft)
    # (b) the entropy mode has no pole: soft at its default operating point
    assert h_ent > 0.5, f'entropy mode should stay soft, H/logK={h_ent}'
    # (c) starvation is at LARGE m, the opposite end from the plan's guess
    assert grad_flat < grad_soft < grad_sharp, (grad_flat, grad_soft, grad_sharp)

    # (d) conditioning: the same 1% relative step in each knob
    u_m2 = probe(membership_mode='fcm', m=1.05 * 1.01)[0]
    u_l2 = probe(membership_mode='entropy', scale_norm='mean',
                 lambda_init=1.0 * 1.01)[0]
    d_m = float(np.abs(u_sharp - u_m2).max())
    d_l = float(np.abs(u_ent - u_l2).max())
    assert d_m > 5 * d_l, f'expected m to be worse conditioned near the pole: ' \
                          f'{d_m:.2e} vs {d_l:.2e}'
    print(f'    H/logK: fcm(m=1.05)={h_sharp:.4f} fcm(m=2)={h_soft:.4f} '
          f'fcm(m=5)={h_flat:.4f} entropy={h_ent:.4f}')
    print(f'    grad centers: {grad_sharp:.2e} / {grad_soft:.2e} / {grad_flat:.2e} '
          f'/ {grad_ent:.2e}   (falls with m, not with sharpness)')
    print(f'    1% knob step -> max|du|: m {d_m:.2e} vs lambda {d_l:.2e} '
          f'({d_m / d_l:.0f}x)')


# ---------------------------------------------------------------- 10
def test_lambda_is_learnable():
    """lambda must receive a gradient and actually move after one optimiser step."""
    x = _x(shape=(4, 4, 4, 3))
    layer = DFKMPooling(num_clusters=3, pool_size=(2, 2), membership_mode='entropy',
                        scale_norm='mean', p_inits=SPREAD_P, lambda_init=1.0)
    layer(x)
    before = layer.current_lambda()

    opt = tf.keras.optimizers.SGD(learning_rate=10.0)
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.square(layer(x, training=True)))
    grads = tape.gradient(loss, layer.trainable_variables)
    named = dict(zip([v.name for v in layer.trainable_variables], grads))
    g_lam = [g for n, g in named.items() if 'lambda' in n][0]

    assert g_lam is not None and abs(float(g_lam.numpy())) > 0, g_lam
    opt.apply_gradients(zip(grads, layer.trainable_variables))
    assert abs(layer.current_lambda() - before) > 1e-6, (before, layer.current_lambda())

    frozen = DFKMPooling(num_clusters=3, pool_size=(2, 2), membership_mode='entropy',
                         lambda_learnable=False, p_inits=SPREAD_P)
    frozen(x)
    assert all('lambda' not in v.name for v in frozen.trainable_variables)


# ---------------------------------------------------------------- 11
def test_uniform_membership_reduces_to_fixed_lp():
    """
    lambda -> lambda_max flattens u, and the layer must become fixed-p Lp pooling
    at p = mean(p_k).  This is the clean ablation: any difference an entropy arm
    shows over fixed-p Lp has to come from the memberships being non-uniform.
    """
    x = _x(shape=(2, 4, 4, 3))
    layer = DFKMPooling(num_clusters=3, pool_size=(2, 2), membership_mode='entropy',
                        scale_norm='mean', p_inits=SPREAD_P, lambda_init=1e3)
    layer(x)
    u = layer.memberships(x)[0].numpy()
    np.testing.assert_allclose(u, 1.0 / 3.0, atol=1e-3)

    p_bar = float(np.mean([layer.p_min + 1 / (1 + np.exp(-r)) * (layer.p_max - layer.p_min)
                           for r in layer.p_raw.numpy()]))
    reference = Fzooling(num_clusters=1, pool_size=(2, 2), fzool_type='wavgf',
                         p_inits=[p_bar])
    reference(x)
    np.testing.assert_allclose(layer(x).numpy(), reference(x).numpy(),
                               rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- 12
def test_aux_loss_zero_when_beta_zero():
    """beta = 0 must leave `losses` empty, or the ablation is not an ablation."""
    x = _x()
    off = _built(x, membership_mode='entropy', aux_loss_weight=0.0)
    off(x)
    assert len(off.losses) == 0, off.losses

    on = _built(x, membership_mode='entropy', aux_loss_weight=1.0)
    on(x)
    assert len(on.losses) == 1 and np.isfinite(float(on.losses[0].numpy()))


# ---------------------------------------------------------------- 13
def test_aux_loss_feeds_centers_gradient():
    """
    Section 3.3 quantified: with the library-default p_k (4.0 +- 0.1) the centers
    are starved -- 1.1e-4 of gradient norm was measured on the real backbone --
    because dp_map = sum_k du_k (p_k - pbar) scales with the SPREAD of the p_k.
    J2 gives the centers an objective that does not pass through p_map at all.
    """
    x = _x(shape=(4, 4, 4, 3))

    def center_grad(beta):
        layer = DFKMPooling(num_clusters=3, pool_size=(2, 2),
                            membership_mode='entropy', scale_norm='mean',
                            aux_loss_weight=beta)     # default p_k: 4.0 +- 0.1
        layer(x)
        layer.centers.assign(np.array([[0.3, 0.4, 0.5], [0.8, 0.9, 1.0],
                                       [1.5, 1.6, 1.7]], dtype=np.float32))
        with tf.GradientTape() as tape:
            out = layer(x, training=True)
            loss = tf.reduce_mean(tf.square(out)) + tf.add_n(layer.losses or [0.0])
        return float(tf.norm(tape.gradient(loss, layer.centers)).numpy())

    starved, fed = center_grad(0.0), center_grad(1.0)
    assert fed > 10 * starved, f'aux loss must lift the center gradient by an ' \
                               f'order of magnitude: {starved:.3e} -> {fed:.3e}'
    print(f'    grad centers: beta=0 {starved:.3e} -> beta=1 {fed:.3e} '
          f'({fed / max(starved, 1e-12):.0f}x)')


# ---------------------------------------------------------------- 14
def test_config_round_trip():
    keys = dict(num_clusters=4, pool_size=(2, 2), strides=(2, 2), padding='SAME',
                membership_mode='entropy', m=1.5, lambda_init=0.7,
                lambda_learnable=False, lambda_min=1e-2, lambda_max=1e2,
                scale_norm='none', aux_loss_weight=0.25, fzool_type='maxf',
                p_inits=[1.0, 2.0, 3.0, 4.0])
    layer = DFKMPooling(**keys)
    cfg = layer.get_config()
    for key, value in keys.items():
        assert cfg[key] == value or list(np.ravel(cfg[key])) == list(np.ravel(value)), key
    restored = DFKMPooling.from_config(cfg)
    for key in keys:
        assert getattr(restored, key if key != 'pool_size' else 'pool_size') is not None

    x = _x(shape=(2, 8, 8, 3))
    model = tf.keras.Sequential([tf.keras.layers.Input((8, 8, 3)),
                                 DFKMPooling(num_clusters=3, pool_size=(2, 2),
                                             membership_mode='entropy',
                                             scale_norm='mean', p_inits=SPREAD_P)])
    expected = model(x).numpy()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'dfkm.keras')
        model.save(path)
        reloaded = tf.keras.models.load_model(
            path, custom_objects={'DFKMPooling': DFKMPooling})
    np.testing.assert_allclose(reloaded(x).numpy(), expected, rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------- 15
def test_padding_same_matches_valid_on_interior():
    """SAME may only differ from VALID where the window actually hangs over."""
    x = _x(shape=(2, 5, 5, 3))
    common = dict(num_clusters=3, pool_size=(2, 2), strides=(2, 2),
                  membership_mode='entropy', scale_norm='mean', p_inits=SPREAD_P)
    valid = DFKMPooling(padding='VALID', **common)
    same = DFKMPooling(padding='SAME', **common)
    valid(x)
    same(x)
    same.centers.assign(valid.centers)
    same.p_raw.assign(valid.p_raw)

    out_v, out_s = valid(x).numpy(), same(x).numpy()
    assert out_v.shape[1:3] == (2, 2) and out_s.shape[1:3] == (3, 3), \
        (out_v.shape, out_s.shape)
    np.testing.assert_allclose(out_s[:, :2, :2], out_v, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- 16
def test_shapes_across_pool_configs():
    for pool_size, strides, C, K in (((2, 2), (2, 2), 3, 3), ((3, 3), (1, 1), 5, 4),
                                     ((2, 2), (1, 1), 1, 2), ((4, 4), (2, 2), 8, 10)):
        x = _x(shape=(2, 8, 8, C))
        layer = DFKMPooling(num_clusters=K, pool_size=pool_size, strides=strides,
                            membership_mode='entropy', scale_norm='mean')
        out = layer(x).numpy()
        exp_h = (8 - pool_size[0]) // strides[0] + 1
        assert out.shape == (2, exp_h, exp_h, C), (out.shape, pool_size, strides)
        assert np.isfinite(out).all()


# ------------------------------------------------------------------ M1 / M2
# The escape routes of section 4 of the plan, and the section 4b controls.

def test_affine_mode_starts_as_the_exponent_layer():
    """
    M1 initialised at gamma=1, beta=0 must reproduce 'exponent' exactly.

    Without this the affine arm would differ from its own baseline at step 0 and
    any gap could be read as a mechanism when it is an initialisation.
    """
    x = _x()
    base = _built(x, membership_mode='entropy', p_inits=SPREAD_P)
    affine = _built(x, membership_mode='entropy', p_inits=SPREAD_P,
                    output_mode='affine')
    affine.centers.assign(base.centers)
    affine.p_raw.assign(base.p_raw)
    np.testing.assert_allclose(affine(x).numpy(), base(x).numpy(),
                               rtol=1e-6, atol=1e-7)


def test_affine_permutation_invariance():
    """Permuting (c_k, p_k, gamma_k, beta_k) together must be a no-op."""
    x = _x()
    perm = np.array([2, 0, 1])
    base = _built(x, membership_mode='entropy', p_inits=SPREAD_P,
                  output_mode='affine')
    base.gamma_k.assign(np.array([[1.0] * 3, [2.0] * 3, [0.5] * 3], dtype=np.float32))
    base.beta_k.assign(np.array([[0.1] * 3, [-0.2] * 3, [0.3] * 3], dtype=np.float32))

    permuted = _built(x, membership_mode='entropy',
                      p_inits=[SPREAD_P[i] for i in perm], output_mode='affine')
    permuted.centers.assign(tf.gather(base.centers, perm))
    permuted.p_raw.assign(tf.gather(base.p_raw, perm))
    permuted.gamma_k.assign(tf.gather(base.gamma_k, perm))
    permuted.beta_k.assign(tf.gather(base.beta_k, perm))

    np.testing.assert_allclose(permuted(x).numpy(), base(x).numpy(),
                               rtol=1e-5, atol=1e-6)


def test_spatial_mode_starts_as_average_pooling():
    """M2 initialised at w = 1/|Omega| is exactly average pooling."""
    x = _x(shape=(2, 4, 4, 3))
    layer = _built(x, membership_mode='entropy', output_mode='spatial')
    expected = tf.nn.avg_pool2d(x, ksize=(2, 2), strides=(2, 2), padding='VALID')
    np.testing.assert_allclose(layer(x).numpy(), expected.numpy(),
                               rtol=1e-5, atol=1e-6)


def test_spatial_weights_can_leave_the_window_range():
    """
    The point of M2: negative weights put the output outside [min(x), max(x)].

    Every M_p, for every p > 0, is trapped inside that interval -- which is the
    structural reason the exponent channel was measured to be worth <1% of the
    output.  This test asserts the new operator is not in the same family, and
    that its weights receive a gradient.
    """
    x = _x(shape=(2, 4, 4, 3))
    layer = _built(x, membership_mode='entropy', output_mode='spatial')
    layer.w_k.assign(np.tile(np.array([[2.5, -1.5, 2.5, -1.5]], dtype=np.float32),
                             (3, 1)))
    out = layer(x).numpy()

    patches = tf.image.extract_patches(x, sizes=[1, 2, 2, 1], strides=[1, 2, 2, 1],
                                       rates=[1, 1, 1, 1], padding='VALID')
    patches = tf.reshape(patches, (2, 2, 2, 4, 3)).numpy()
    lo, hi = patches.min(axis=3), patches.max(axis=3)
    assert ((out < lo - 1e-6) | (out > hi + 1e-6)).any(), \
        'M2 with negative weights must be able to leave [min(x), max(x)]'

    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.square(layer(x, training=True)))
    g = tape.gradient(loss, layer.w_k)
    assert g is not None and float(tf.norm(g).numpy()) > 0
    assert not any('p_raw' in v.name for v in layer.trainable_variables), \
        'the exponent branch is unused in spatial mode and must not be trainable'


def test_uniform_routing_is_content_independent():
    """Control (4b, row 2): same parameters, no dependence on the input."""
    x = _x()
    layer = _built(x, membership_mode='entropy', routing='uniform',
                   p_inits=SPREAD_P)
    u_a = layer.memberships(x)[0].numpy()
    u_b = layer.memberships(x * 3.0 + 0.5)[0].numpy()
    np.testing.assert_allclose(u_a, 1.0 / 3.0, atol=1e-6)
    np.testing.assert_allclose(u_a, u_b, atol=1e-6)


def test_random_routing_freezes_the_partition():
    """Control (4b, row 1): the partition exists but is never learned."""
    x = _x()
    layer = _built(x, membership_mode='entropy', routing='random', p_inits=SPREAD_P)
    names = [v.name for v in layer.trainable_variables]
    assert not any('centers' in n for n in names), names
    before = layer.centers.numpy().copy()
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.square(layer(x, training=True)))
    grads = tape.gradient(loss, layer.trainable_variables)
    tf.keras.optimizers.SGD(learning_rate=1.0).apply_gradients(
        zip(grads, layer.trainable_variables))
    np.testing.assert_array_equal(layer.centers.numpy(), before)


def test_added_parameter_counts_match_the_registration():
    """MECHANISMS.md quotes these; a drift between doc and code is a real defect."""
    x = _x(shape=(2, 4, 4, 8))
    K, C, win = 10, 8, 4
    base = DFKMPooling(num_clusters=K, pool_size=(2, 2), membership_mode='entropy')
    affine = DFKMPooling(num_clusters=K, pool_size=(2, 2), membership_mode='entropy',
                         output_mode='affine')
    spatial = DFKMPooling(num_clusters=K, pool_size=(2, 2), membership_mode='entropy',
                          output_mode='spatial')
    for layer in (base, affine, spatial):
        layer(x)

    n = lambda l: int(sum(np.prod(w.shape) for w in l.weights))
    assert n(affine) - n(base) == 2 * K * C, (n(affine), n(base))     # M1: 2KC
    assert n(spatial) - n(base) == K * win, (n(spatial), n(base))     # M2: K|Omega|


# ---------------------------------------------------------------- 24
def test_adaptive_nests_its_own_baseline_at_large_delta():
    """
    phi_delta -> d~^2 as delta -> inf, so each adaptive arm must collapse onto the
    delta-free arm it is paired against -- entropy onto 'dfkm', fcm onto 'mavg'.

    This is what makes the 2x2 readable.  If the adaptive arms started somewhere
    else, a measured difference would confound "delta left infinity" with "the arm
    began from a different membership", and no sweep over delta could separate the
    two.  The fcm limit holds because log mean_k(sq) is constant across k and the
    softmax subtracts it.
    """
    x = _x()
    for kwargs in ({'membership_mode': 'entropy', 'scale_norm': 'mean'},
                   {'membership_mode': 'fcm', 'm': 2.0}):
        plain = _built(x, **kwargs)
        adapt = _built(x, distance_mode='adaptive', delta=1e7, **kwargs)
        adapt.centers.assign(plain.centers)
        adapt.lambda_raw.assign(plain.lambda_raw)
        np.testing.assert_allclose(plain.memberships(x)[0].numpy(),
                                   adapt.memberships(x)[0].numpy(),
                                   rtol=1e-4, atol=1e-5,
                                   err_msg=f'no nesting for {kwargs}')


# ---------------------------------------------------------------- 25
def test_adaptive_reaches_the_l21_regime_at_small_delta():
    """
    The other limit: phi_delta -> ||g|| as delta -> 0.

    This is the half of DFKM the entropy port left out -- the robust end, where an
    outlier window pulls on the centers linearly instead of quadratically.  Without
    this assertion `delta` could be wired in backwards and the sweep would still
    look plausible, since both limits produce valid memberships.
    """
    x = _x()
    layer = _built(x, membership_mode='entropy', distance_mode='adaptive', delta=1e-6)
    sq, _ = layer._distances(x, 1e-6)
    sq_n = sq / (tf.reduce_mean(sq, axis=-1, keepdims=True) + 1e-6)
    np.testing.assert_allclose(layer._adaptive(sq, 1e-6).numpy(),
                               tf.sqrt(sq_n).numpy(), rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- 26
def test_adaptive_is_scale_invariant_in_both_modes():
    """
    phi(alpha d) != alpha^2 phi(d): with a fixed delta the adaptive loss is NOT
    scale-homogeneous, which is why it is applied to d~ = d/sqrt(mean_k d^2) and
    not to d.  Applied to raw distances it would reintroduce the drift test 4
    records, and delta would mean something different at every layer and epoch --
    so a swept value would not name a fixed geometry.  This test is the guard on
    that decision; it fails if anyone feeds `_adaptive` an unnormalised distance.

    That guard has a price, and it is worth knowing before someone removes it to
    "restore DFKM's robustness": normalising per location sets mean_k(d~^2) = 1
    everywhere, so outliers are no longer far by the time phi sees them and the
    robustness does not survive either.  `diagnose_adaptive.py` measures both
    halves -- 1.11x -> 1.10x here against 104.8x -> 9.8x under one shared scale --
    and the conclusion is to keep the normalisation: it caps outlier influence
    harder than adaptive loss does.  Deleting this test to chase the other regime
    trades a working guarantee for a weaker one.
    """
    x = _x()
    for kwargs in ({'membership_mode': 'entropy'}, {'membership_mode': 'fcm', 'm': 2.0}):
        layer = _built(x, distance_mode='adaptive', delta=1.0, **kwargs)
        u1 = layer.memberships(x)[0].numpy()
        layer.centers.assign(layer.centers * 5.0)
        u2 = layer.memberships(x * 5.0)[0].numpy()
        np.testing.assert_allclose(u1, u2, rtol=1e-4, atol=1e-5,
                                   err_msg=f'adaptive drifts with scale for {kwargs}')


TESTS = [
    test_fcm_mode_matches_fzooling_exactly,
    test_memberships_sum_to_one,
    test_fcm_is_scale_invariant,
    test_entropy_raw_is_not_scale_invariant,
    test_entropy_normalised_restores_invariance,
    test_permutation_invariance,
    test_forward_backward_finite_at_a_center,
    test_finite_at_lambda_clamps,
    test_fcm_membership_saturates_and_is_ill_conditioned_at_small_m,
    test_lambda_is_learnable,
    test_uniform_membership_reduces_to_fixed_lp,
    test_aux_loss_zero_when_beta_zero,
    test_aux_loss_feeds_centers_gradient,
    test_config_round_trip,
    test_padding_same_matches_valid_on_interior,
    test_shapes_across_pool_configs,
    test_affine_mode_starts_as_the_exponent_layer,
    test_affine_permutation_invariance,
    test_spatial_mode_starts_as_average_pooling,
    test_spatial_weights_can_leave_the_window_range,
    test_uniform_routing_is_content_independent,
    test_random_routing_freezes_the_partition,
    test_added_parameter_counts_match_the_registration,
    test_adaptive_nests_its_own_baseline_at_large_delta,
    test_adaptive_reaches_the_l21_regime_at_small_delta,
    test_adaptive_is_scale_invariant_in_both_modes,
]


if __name__ == '__main__':
    failures = []
    for test in TESTS:
        try:
            test()
            print(f'PASS: {test.__name__}')
        except Exception as exc:                      # keep going, report the set
            failures.append((test.__name__, exc))
            print(f'FAIL: {test.__name__}: {exc}')
    print(f'\n{len(TESTS) - len(failures)}/{len(TESTS)} passed')
    if failures:
        raise SystemExit(1)
