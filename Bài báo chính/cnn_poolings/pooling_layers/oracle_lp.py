"""
The exponent-channel ceiling arm (PROMPT.md section 3c, DFKM_POOLING_PLAN.md 1.1).

`Fzooling` reaches the network through exactly one scalar per pooling window: the
Lp exponent p_{b,ij}.  ADAPTIVE_V2_REVIEW.md section 8.3 argues that this is a
hard ceiling -- accuracy was measured flat for fixed p in [1, 4] -- but that
measurement fixed p globally, so it cannot rule out a *spatially varying* choice
of p being worth something.  This layer separates the two questions by routing
the exponent as freely as the architecture allows, with the FCM machinery removed:

  router='global'  one learnable exponent for the whole layer (optionally one per
                   channel).  The no-routing reference point.
  router='conv'    the exponent is predicted per output window by a 1x1 conv on
                   the window-averaged input.  Strictly more expressive than the
                   FCM router, which must first compress the same input into K
                   memberships and can then only produce convex combinations of K
                   learnable exponents; the conv router can emit any exponent in
                   [p_min, p_max] as any linear function of the window's channel
                   means.  Whatever accuracy exponent-routing can buy, this arm
                   gets at least that much.

Honest about what it is: an upper bound on *learnable* exponent routing under
this backbone and budget, not a literal oracle.  A literal oracle would solve for
the loss-minimising p per image at test time, which is not something a trained
network can be asked for.  So a high ceiling here does not guarantee FCM routing
can reach it, but a LOW ceiling does close the question -- nothing routing the
exponent can beat an arm that routes it freely.
"""
import tensorflow as tf
from tensorflow.keras.layers import Layer

from .lp_core import normalised_lp_pool, window_validity


class OracleLpPooling2D(Layer):
    def __init__(self, pool_size=(2, 2), strides=None, padding='VALID',
                 router='conv', p_init=2.0, p_min=1e-4, p_max=2e1,
                 per_channel=False, **kwargs):
        super().__init__(**kwargs)
        if router not in ('global', 'conv'):
            raise ValueError(f"router must be 'global' or 'conv', got {router!r}")
        self.pool_size = tuple(pool_size)
        self.strides = tuple(strides) if strides is not None else tuple(pool_size)
        self.padding = padding.upper()
        self.router = router
        self.p_init = p_init
        self.p_min = p_min
        self.p_max = p_max
        self.per_channel = per_channel

    def _squash(self, raw):
        # Eq. 5's squashing, shared with Fzooling so the two arms live on the same
        # exponent scale and a comparison between them is a comparison of routing.
        return self.p_min + tf.sigmoid(raw) * (self.p_max - self.p_min)

    def _inverse_squash(self, p):
        frac = min(max((p - self.p_min) / (self.p_max - self.p_min), 1e-4), 1 - 1e-4)
        return float(tf.math.log(frac / (1.0 - frac)))

    def build(self, input_shape):
        C = int(input_shape[-1])
        bias0 = self._inverse_squash(self.p_init)

        if self.router == 'global':
            shape = (C,) if self.per_channel else ()
            self.p_raw = self.add_weight(
                name='p_raw', shape=shape,
                initializer=tf.keras.initializers.Constant(bias0), trainable=True)
        else:
            out = C if self.per_channel else 1
            # Zero kernel + logit(p_init) bias: the layer starts as fixed-p Lp
            # pooling and has to earn any spatial variation, so a difference
            # against the fixed-p arm cannot come from a different starting point.
            self.route_kernel = self.add_weight(
                name='route_kernel', shape=(C, out),
                initializer='zeros', trainable=True)
            self.route_bias = self.add_weight(
                name='route_bias', shape=(out,),
                initializer=tf.keras.initializers.Constant(bias0), trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        eps = 1e-6
        B = tf.shape(inputs)[0]

        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, self.pool_size[0], self.pool_size[1], 1],
            strides=[1, self.strides[0], self.strides[1], 1],
            rates=[1, 1, 1, 1],
            padding=self.padding)
        out_H, out_W = tf.shape(patches)[1], tf.shape(patches)[2]
        window_size = self.pool_size[0] * self.pool_size[1]
        C = tf.shape(inputs)[-1]
        patches = tf.reshape(patches, (B, out_H, out_W, window_size, C))

        if self.router == 'global':
            p_map = self._squash(self.p_raw)
            p_map = tf.reshape(p_map, (1, 1, 1, -1)) * tf.ones((B, out_H, out_W, 1),
                                                               dtype=patches.dtype)
        else:
            # Same summary of the window the membership branch sees: the channel
            # means over the window (tf.nn.avg_pool2d on the input), so the two
            # routers differ in what they may compute, not in what they observe.
            summary = tf.nn.avg_pool2d(inputs, ksize=self.pool_size,
                                       strides=self.strides, padding=self.padding)
            p_map = self._squash(tf.tensordot(summary, self.route_kernel, axes=[[3], [0]])
                                 + self.route_bias)

        p_bcast = tf.expand_dims(p_map, axis=3)                 # (B,oH,oW,1,1|C)
        return normalised_lp_pool(
            tf.math.log(tf.abs(patches) + eps), p_bcast, p_map, window_size, axis=3,
            valid=window_validity(inputs, self.pool_size, self.strides, self.padding,
                                  window_size))

    def current_p(self):
        """Scalar summary of the exponent for logging (routers differ in shape)."""
        if self.router == 'global':
            return float(tf.reduce_mean(self._squash(self.p_raw)).numpy())
        return float(tf.reduce_mean(self._squash(self.route_bias)).numpy())

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'pool_size': self.pool_size, 'strides': self.strides,
            'padding': self.padding, 'router': self.router,
            'p_init': self.p_init, 'p_min': self.p_min, 'p_max': self.p_max,
            'per_channel': self.per_channel,
        })
        return config
