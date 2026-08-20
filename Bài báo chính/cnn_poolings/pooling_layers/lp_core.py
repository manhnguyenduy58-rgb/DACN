"""
Eq. 8 of TSP_CMC_74033 -- the normalised Lp (power) mean, and its padding mask.

These two functions belong to the paper's own pooling family: `Fzooling` uses them
to evaluate Mmax (Eq. 7) and Mavg (Eq. 6). They previously lived in
adaptive_k_v2.py, which was an extension of the paper rather than part of it, so
they moved here when that extension was removed.

The log-domain formulation is not a stylistic choice. See `normalised_lp_pool`
below for why the direct form cannot be computed in float32 over the exponent
range these layers allow, and why the obvious `pow(pooled + eps, 1/p)` guard is
worse than the problem it was added to fix.
"""
import tensorflow as tf


def window_validity(inputs, pool_size, strides, padding, window_size, extra_rank=0):
    """
    1.0 for real elements and 0.0 for zero padding, shaped to broadcast over the
    extracted patches. Returns None under 'VALID', where nothing is padded.

    tf.image.extract_patches pads with zeros and gives no way to tell a padded entry
    from a genuine zero activation -- post-ReLU maps are full of those -- so the mask
    is recovered by running the same extraction over a tensor of ones. One channel is
    enough; it broadcasts across the rest.
    """
    if padding != 'SAME':
        return None
    v = tf.image.extract_patches(
        images=tf.ones_like(inputs[..., :1]),
        sizes=[1, pool_size[0], pool_size[1], 1],
        strides=[1, strides[0], strides[1], 1],
        rates=[1, 1, 1, 1],
        padding='SAME'
    )
    shape = [tf.shape(v)[0], tf.shape(v)[1], tf.shape(v)[2], window_size]
    return tf.reshape(v, shape + [1] * (extra_rank + 1))


def normalised_lp_pool(log_patches, p_pow, p_root, window_size, axis, valid=None):
    """
    Eq. 8, the normalised Lp (power) mean, evaluated in the log domain:

        M_p(x) = exp( ( logsumexp_n(p * log|x_n|) - log N ) / p )

    Algebraically this is the same as ``mean_n(|x_n|^p) ** (1/p)``, but the direct
    form cannot be computed in float32 across the exponent range this layer allows.
    At p = 20 a window of eps-sized activations gives |x|^p ~ 1e-120, which flushes
    to zero, and the root then hits pow(0, 1/p) with its infinite derivative.

    The code used to paper over that with ``pow(pooled + eps, 1/p)``. That guard is
    worse than the problem: adding eps to the *mean* puts a hard floor of eps^(1/p)
    on the OUTPUT, and the floor grows with the exponent -- 1e-6 at p=1, 0.032 at
    p=4, 0.100 at p=6, 0.501 at p=20. A dead window then pooled to half the
    channel's dynamic range instead of to zero, the distortion scaled with the very
    quantity any p-sweep is measuring, and a signal-free window still pushed a
    gradient onto the exponents. logsumexp subtracts the row max internally, so it
    has no underflow to guard against and a window of eps pools to exactly eps at
    every p.

    `p_pow` multiplies the logs and `p_root` divides them back; they are the same
    exponent, passed separately only because the two callers broadcast it against
    different ranks.

    `valid` marks real elements with 1 and zero padding with 0 (see
    `window_validity`). Passing it averages over the elements that exist instead of
    over the full window, which is what tf.nn.avg_pool2d does to the memberships --
    without it the two halves of the layer would disagree about the border, the Lp
    branch diluting edge windows with padded zeros while the membership branch does
    not. `None` means every element is real, which is the case under 'VALID'.
    """
    weighted = p_pow * log_patches
    if valid is None:
        log_count = tf.math.log(tf.cast(window_size, weighted.dtype))
    else:
        valid = tf.cast(valid, weighted.dtype)
        # A finite penalty rather than -inf: exp() drives it to zero inside the
        # logsumexp all the same, but inf never enters the graph, so the backward
        # pass cannot produce inf - inf.
        weighted -= (1.0 - valid) * tf.cast(1e30, weighted.dtype)
        log_count = tf.math.log(tf.reduce_sum(valid, axis=axis))
    log_mean = tf.reduce_logsumexp(weighted, axis=axis) - log_count
    return tf.exp(log_mean / p_root)
