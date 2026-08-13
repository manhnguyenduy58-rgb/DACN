"""Focused regression tests for the corrected AdaptiveKFzoolingV2 mask."""

import numpy as np
import tensorflow as tf

from cnn_poolings.callbacks import TemperatureAnnealing
from cnn_poolings.pooling_layers.adaptive_k_v2 import AdaptiveKFzoolingV2
from cnn_poolings.pooling_layers.fzooling import Fzooling


def _built_layer(mask_order='membership'):
    layer = AdaptiveKFzoolingV2(
        k_min=2,
        k_max=10,
        q_init=6.0,
        mask_mode='location',
        mask_order=mask_order,
        temperature=0.1,
    )
    layer.build((None, 2, 2, 4))
    return layer


def test_rank_mask_keeps_dominant_cluster():
    layer = _built_layer()
    memberships = tf.one_hot([[[9]]], depth=10, dtype=tf.float32)
    k_soft = tf.constant([[[2.27]]], dtype=tf.float32)

    mask = layer._location_mask(k_soft, memberships)
    normalized = layer._normalize_masked_memberships(
        memberships, mask, tf.constant(1e-6, dtype=tf.float32)
    )

    np.testing.assert_allclose(mask.numpy()[0, 0, 0, 9], 1.0, atol=1e-6)
    np.testing.assert_allclose(normalized.numpy().sum(axis=-1), 1.0, atol=1e-6)
    np.testing.assert_allclose(normalized.numpy()[0, 0, 0, 9], 1.0, atol=1e-6)


def test_rank_mask_is_permutation_invariant():
    layer = _built_layer()
    memberships = tf.constant([[[[0.02, 0.08, 0.55, 0.25, 0.10,
                                    0.00, 0.00, 0.00, 0.00, 0.00]]]])
    p_k = tf.constant([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    k_soft = tf.constant([[[2.5]]], dtype=tf.float32)
    permutation = tf.constant([7, 2, 9, 0, 5, 1, 8, 4, 6, 3])

    def routed_p(u, p):
        mask = layer._location_mask(k_soft, u)
        routed = layer._normalize_masked_memberships(u, mask, 1e-6)
        return tf.reduce_sum(routed * p, axis=-1)

    original = routed_p(memberships, p_k)
    permuted = routed_p(
        tf.gather(memberships, permutation, axis=-1),
        tf.gather(p_k, permutation),
    )
    np.testing.assert_allclose(original.numpy(), permuted.numpy(), atol=1e-6)


def test_underflow_falls_back_to_valid_memberships():
    layer = _built_layer(mask_order='index')
    memberships = tf.one_hot([[[9]]], depth=10, dtype=tf.float32)
    k_soft = tf.constant([[[2.27]]], dtype=tf.float32)
    mask = layer._location_mask(k_soft, memberships)

    normalized = layer._normalize_masked_memberships(memberships, mask, 1e-6)
    p_k = tf.cast(tf.range(1, 11), tf.float32)
    p_map = tf.reduce_sum(normalized * p_k, axis=-1)

    np.testing.assert_allclose(normalized.numpy().sum(axis=-1), 1.0, atol=1e-6)
    assert np.isfinite(p_map.numpy()).all()
    assert float(p_map.numpy()[0, 0, 0]) >= 1.0


def test_config_preserves_mask_order():
    layer = _built_layer()
    restored = AdaptiveKFzoolingV2.from_config(layer.get_config())
    assert restored.mask_order == 'membership'


def test_temperature_annealing_skips_location_mode_by_default():
    layer = _built_layer()
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2, 2, 4)),
        layer,
    ])
    callback = TemperatureAnnealing(t_start=1.0, t_end=0.01, epochs=2,
                                    verbose=False)
    callback.set_model(model)
    callback.on_epoch_begin(0)
    np.testing.assert_allclose(float(layer.temperature.numpy()), 0.1, atol=1e-7)


def test_forward_and_backward_stay_finite_at_a_center():
    layer = AdaptiveKFzoolingV2(
        k_min=2,
        k_max=10,
        pool_size=(2, 2),
        p_inits=np.linspace(1.0, 10.0, 10),
        q_init=6.0,
        learnable_q=False,
        mask_mode='location',
        mask_order='membership',
        normalize_input=False,
        temperature=0.1,
    )
    x = tf.Variable(tf.fill((1, 2, 2, 1), 9.0))
    layer(x)  # Build before assigning deterministic centers.
    layer.centers.assign(np.arange(10, dtype=np.float32).reshape(10, 1))

    with tf.GradientTape() as tape:
        output = layer(x, training=True)
        loss = tf.reduce_sum(output)
    gradients = tape.gradient(loss, [x] + layer.trainable_variables)

    assert np.isfinite(output.numpy()).all()
    for gradient in gradients:
        if gradient is not None:
            assert np.isfinite(gradient.numpy()).all()


def test_parent_frozen_path_still_matches_fixed_fzooling():
    """
    Frozen at K = num_clusters the layer must collapse onto plain Fzooling.

    q_init=2 (i.e. the paper's m=2), a fixed q, no input normalisation and a
    per-layer mask are the settings that reproduce the pre-merge AdaptiveKFzooling
    exactly -- that class is gone, its behaviour lives on in this configuration.
    """
    tf.keras.utils.set_random_seed(7)
    x = tf.random.uniform((2, 4, 4, 3), minval=0.05, maxval=2.0)
    fixed = Fzooling(num_clusters=3, pool_size=(2, 2), fzool_type='wavgf')
    adaptive = AdaptiveKFzoolingV2(k_min=1, k_max=3, pool_size=(2, 2),
                                   fzool_type='wavgf', q_init=2.0,
                                   learnable_q=False, mask_mode='layer',
                                   normalize_input=False)
    fixed(x)
    adaptive(x)

    adaptive.centers.assign(fixed.centers)
    adaptive.p_raw.assign(fixed.p_raw)
    adaptive.freeze_k(3)

    np.testing.assert_allclose(
        adaptive(x).numpy(), fixed(x).numpy(), rtol=1e-5, atol=1e-6
    )


def test_no_mask_mode_is_an_exact_membership_ablation():
    layer = AdaptiveKFzoolingV2(
        k_min=2,
        k_max=4,
        pool_size=(2, 2),
        q_init=3.0,
        learnable_q=False,
        mask_mode='none',
        normalize_input=False,
    )
    x = tf.random.uniform((2, 4, 4, 3), minval=0.05, maxval=2.0, seed=11)
    output = layer(x, training=False)

    u = layer._memberships_q(x, layer.centers, layer.k_max, 1e-6, layer._q())
    p_k = layer.p_min + tf.sigmoid(layer.p_raw) * (layer.p_max - layer.p_min)
    u_pooled = tf.nn.avg_pool2d(u, ksize=layer.pool_size,
                                strides=layer.strides, padding=layer.padding)
    p_map = tf.reduce_sum(
        u_pooled * tf.reshape(p_k, (1, 1, 1, -1)), axis=-1, keepdims=True
    )
    expected = layer._lp_pool(x, p_map, 1e-6)

    np.testing.assert_allclose(output.numpy(), expected.numpy(), rtol=1e-5,
                               atol=1e-6)


def _mixture_pair(pool_mode, p_inits):
    layer = AdaptiveKFzoolingV2(
        k_min=2, k_max=4, pool_size=(2, 2), q_init=6.0, learnable_q=True,
        mask_mode='location', normalize_input=False, p_inits=p_inits,
        pool_mode=pool_mode, temperature=0.5,
    )
    layer.build((None, 4, 4, 3))
    return layer


def test_mixture_matches_exponent_when_p_k_are_equal():
    """The two pooling modes are the same operator whenever the p_k coincide."""
    tf.keras.utils.set_random_seed(3)
    x = tf.random.uniform((2, 4, 4, 3), minval=0.05, maxval=2.0)
    flat = [4.0, 4.0, 4.0, 4.0]

    exponent = _mixture_pair('exponent', flat)
    mixture = _mixture_pair('mixture', flat)
    mixture.centers.assign(exponent.centers)
    mixture.p_raw.assign(exponent.p_raw)

    np.testing.assert_allclose(mixture(x, training=False).numpy(),
                               exponent(x, training=False).numpy(),
                               rtol=1e-5, atol=1e-6)


def test_mixture_is_a_distinct_operator_with_a_usable_gradient():
    """
    With spread p_k the two modes are genuinely different pooling operators, and
    both must stay differentiable w.r.t. the centers.

    Note what this deliberately does NOT assert: mixing pooled outputs does not
    give a dramatically larger gradient than averaging exponents.  Once the p_k
    are spread, the exponent mode already couples to the routing through
    M'_p * std(p_k), which is the same order as std_k(M_{p_k}); measured here the
    ratio is ~1.1x, not the order of magnitude the mixture form suggests.  The
    initialisation of p_k, not the pooling form, is what governs gradient scale.
    """
    tf.keras.utils.set_random_seed(5)
    x = tf.random.uniform((4, 4, 4, 3), minval=0.05, maxval=2.0)
    spread = [1.0, 3.0, 6.0, 10.0]

    outs, norms = {}, {}
    reference = _mixture_pair('exponent', spread)
    for mode in ('exponent', 'mixture'):
        layer = _mixture_pair(mode, spread)
        layer.centers.assign(reference.centers)
        layer.p_raw.assign(reference.p_raw)
        with tf.GradientTape() as tape:
            out = layer(x, training=True)
            loss = tf.reduce_mean(tf.square(out))
        grad = tape.gradient(loss, layer.centers)
        assert grad is not None and np.isfinite(grad.numpy()).all()
        outs[mode] = out.numpy()
        norms[mode] = float(tf.norm(grad).numpy())

    relative = (np.abs(outs['mixture'] - outs['exponent']).mean()
                / np.abs(outs['exponent']).mean())
    assert relative > 0.01, f'modes are indistinguishable: {relative}'
    assert min(norms.values()) > 0.0, norms


def test_per_channel_p_matches_scalar_when_channels_agree():
    """
    p_raw (K, C) is a strict generalisation of p_raw (K,).

    Initialised so every channel holds the same exponent, the per-channel layer
    must reproduce the scalar layer exactly -- in both pooling modes.
    """
    tf.keras.utils.set_random_seed(13)
    x = tf.random.uniform((2, 4, 4, 3), minval=0.05, maxval=2.0)
    spread = [1.0, 2.5, 4.0, 6.0]

    for pool_mode in ('exponent', 'mixture'):
        scalar = AdaptiveKFzoolingV2(
            k_min=2, k_max=4, pool_size=(2, 2), q_init=6.0, mask_mode='location',
            normalize_input=False, p_inits=spread, pool_mode=pool_mode)
        per_channel = AdaptiveKFzoolingV2(
            k_min=2, k_max=4, pool_size=(2, 2), q_init=6.0, mask_mode='location',
            normalize_input=False, p_inits=spread, pool_mode=pool_mode,
            p_per_channel=True)
        scalar(x, training=False)
        per_channel(x, training=False)
        per_channel.centers.assign(scalar.centers)

        assert scalar.p_raw.shape == (4,), scalar.p_raw.shape
        assert per_channel.p_raw.shape == (4, 3), per_channel.p_raw.shape
        np.testing.assert_allclose(
            per_channel.p_raw.numpy(),
            np.repeat(scalar.p_raw.numpy()[:, None], 3, axis=1), rtol=1e-6)

        np.testing.assert_allclose(per_channel(x, training=False).numpy(),
                                   scalar(x, training=False).numpy(),
                                   rtol=1e-5, atol=1e-6)


def test_per_channel_p_trains_channels_apart():
    """Each channel's exponent must receive its own gradient."""
    tf.keras.utils.set_random_seed(17)
    x = tf.random.uniform((4, 4, 4, 3), minval=0.05, maxval=2.0)
    layer = AdaptiveKFzoolingV2(
        k_min=2, k_max=4, pool_size=(2, 2), q_init=6.0, mask_mode='location',
        normalize_input=False, p_inits=[1.0, 2.5, 4.0, 6.0], p_per_channel=True)
    weights = tf.constant([1.0, 5.0, 20.0])       # break the channel symmetry

    with tf.GradientTape() as tape:
        loss = tf.reduce_mean(tf.square(layer(x, training=True)) * weights)
    grad = tape.gradient(loss, layer.p_raw)

    assert grad is not None and np.isfinite(grad.numpy()).all()
    assert grad.shape == (4, 3), grad.shape
    per_channel_norm = np.linalg.norm(grad.numpy(), axis=0)
    assert per_channel_norm.min() > 0, per_channel_norm
    assert per_channel_norm.max() / per_channel_norm.min() > 2, per_channel_norm


def test_config_preserves_pool_mode():
    layer = AdaptiveKFzoolingV2(k_max=4, pool_mode='mixture')
    assert layer.get_config()['pool_mode'] == 'mixture'
    assert AdaptiveKFzoolingV2.from_config(layer.get_config()).pool_mode == 'mixture'
    try:
        AdaptiveKFzoolingV2(pool_mode='nonsense')
    except ValueError:
        pass
    else:
        raise AssertionError('pool_mode must reject unknown values')


if __name__ == '__main__':
    tests = [
        test_rank_mask_keeps_dominant_cluster,
        test_rank_mask_is_permutation_invariant,
        test_underflow_falls_back_to_valid_memberships,
        test_config_preserves_mask_order,
        test_temperature_annealing_skips_location_mode_by_default,
        test_forward_and_backward_stay_finite_at_a_center,
        test_parent_frozen_path_still_matches_fixed_fzooling,
        test_no_mask_mode_is_an_exact_membership_ablation,
        test_mixture_matches_exponent_when_p_k_are_equal,
        test_mixture_is_a_distinct_operator_with_a_usable_gradient,
        test_config_preserves_pool_mode,
        test_per_channel_p_matches_scalar_when_channels_agree,
        test_per_channel_p_trains_channels_apart,
    ]
    for test in tests:
        test()
        print(f"PASS: {test.__name__}")
