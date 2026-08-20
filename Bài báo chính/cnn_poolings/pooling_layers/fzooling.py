import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from .lp_core import normalised_lp_pool, window_validity


class Fzooling(Layer):
    """
    FCM-driven soft pooling layer (Mavg / Mmax) as defined in Section 3 of the paper.
    fzool_type='wavgf' -> Membership Averaging (Eq. 6); 'maxf' -> Membership Maxing (Eq. 7).
    """
    def __init__(self, num_clusters=3, pool_size=(2, 2), strides=None, padding='VALID',
                 p_inits=None, p_min=1e-4, p_max=2e1, m=2.0, fzool_type='wavgf', **kwargs):
        super(Fzooling, self).__init__(**kwargs)
        self.num_clusters = num_clusters
        self.pool_size = pool_size
        self.strides = strides if strides is not None else pool_size
        self.padding = padding.upper()
        self.p_min = p_min
        self.p_max = p_max
        self.p_inits = p_inits
        self.m = m  # fuzzifier (paper fixes m = 2.0, Eq. 4)
        self.fzool_type = fzool_type.lower()

    def build(self, input_shape):
        C = input_shape[-1]
        default_p = (self.p_min + self.p_max) / 5.0
        noise = np.random.normal(loc=0.0, scale=0.1, size=self.num_clusters)
        p_init_values = np.clip(default_p + noise, self.p_min, self.p_max) if self.p_inits is None else np.asarray(self.p_inits)

        # Eq. 5: p_k = p_min + sigmoid(p_raw) * (p_max - p_min) -> initialize p_raw via the
        # inverse sigmoid (logit) of the desired starting fraction, so init matches p_init_values.
        frac = np.clip((p_init_values - self.p_min) / (self.p_max - self.p_min), 1e-4, 1.0 - 1e-4)
        p_raw_init = np.log(frac / (1.0 - frac))

        self.p_raw = self.add_weight(
            name='p_raw',
            shape=(self.num_clusters,),
            initializer=tf.keras.initializers.Constant(p_raw_init),
            trainable=True
        )
        self.centers = self.add_weight(
            name='centers',
            shape=(self.num_clusters, C),
            initializer='glorot_uniform',
            trainable=True
        )

        super().build(input_shape)

    def call(self, inputs):
        eps = 1e-6
        B, H, W, C = tf.shape(inputs)[0], tf.shape(inputs)[1], tf.shape(inputs)[2], tf.shape(inputs)[3]

        # Eq. 3: per-location distance to each cluster center (Euclidean norm, not squared)
        x_reshaped = tf.reshape(inputs, [B, H * W, C])
        x_exp = tf.expand_dims(x_reshaped, 2)
        centers_exp = tf.reshape(self.centers, [1, 1, self.num_clusters, C])
        # eps goes *under* the root, not after it. tf.norm(v) + eps has an infinite
        # derivative at v = 0, so a location sitting exactly on a center backpropagates
        # inf * 0 = NaN into the centers; the trailing eps only guards the forward
        # value. sqrt(sum(v^2) + eps^2) has the same eps floor and stays differentiable.
        diff = x_exp - centers_exp
        dists = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=-1) + eps * eps)
        dists = tf.reshape(dists, [B, H, W, self.num_clusters])

        # Eq. 4: standard FCM membership with fuzzifier m.
        # u_k = [ sum_l (d_k/d_l)^(2/(m-1)) ]^-1  ==  d_k^-q / sum_l d_l^-q ,  q = 2/(m-1).
        # The right-hand form is algebraically identical but avoids materializing the
        # (B,H,W,K,K) ratio tensor, which would be ~10 GB at B=32, 224x224, K=41.
        #
        # Evaluated as softmax(-q log d) rather than d^-q / sum d^-q. Same value, but
        # the direct form overflows float32 as the fuzzifier sharpens: a pixel sitting
        # on a center hits the eps floor d=1e-6, and d^-q is 2.3e36 at m=1.33 (q=6.06)
        # and +inf at m=1.25 (q=8), against a float32 ceiling of 3.4e38. Softmax
        # subtracts the row max internally, so it has no such limit.
        q = 2.0 / (self.m - 1.0)
        memberships = tf.nn.softmax(-q * tf.math.log(dists), axis=-1)  # (B,H,W,K)

        # Eq. 5: squashed, per-cluster pooling exponents
        p_k = self.p_min + tf.sigmoid(self.p_raw) * (self.p_max - self.p_min)

        # Window-averaged membership -> a single exponent per pooling window (Eqs. 6/7
        # are evaluated at output resolution, one p_{b,ij} per window, as in Fig. 5).
        u_pooled = tf.nn.avg_pool2d(memberships, ksize=self.pool_size, strides=self.strides, padding=self.padding)

        if self.fzool_type == 'wavgf':
            # Eq. 6: Membership Averaging
            p_map = tf.reduce_sum(u_pooled * tf.reshape(p_k, (1, 1, 1, -1)), axis=-1, keepdims=True)
        elif self.fzool_type == 'maxf':
            # Eq. 7: Membership Maxing
            k_star = tf.argmax(u_pooled, axis=-1)
            p_map = tf.gather(p_k, k_star)[..., tf.newaxis]
        else:
            raise ValueError(f"Unknown fzool_type '{self.fzool_type}'")

        # Eq. 8: normalized Lp pooling with a single exponent p_{b,ij} shared by every
        # element of the window, for both the power and the root.
        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, self.pool_size[0], self.pool_size[1], 1],
            strides=[1, self.strides[0], self.strides[1], 1],
            rates=[1, 1, 1, 1],
            padding=self.padding
        )
        out_H = tf.shape(patches)[1]
        out_W = tf.shape(patches)[2]
        window_size = self.pool_size[0] * self.pool_size[1]
        patches = tf.reshape(patches, (B, out_H, out_W, window_size, C))

        # Evaluated in the log domain -- see normalised_lp_pool for why the previous
        # `pow(mean + eps, 1/p)` form put a p-dependent floor on the output.
        p_bcast = tf.reshape(p_map, (B, out_H, out_W, 1, 1))
        return normalised_lp_pool(
            tf.math.log(tf.abs(patches) + eps), p_bcast, p_map, window_size, axis=3,
            valid=window_validity(inputs, self.pool_size, self.strides, self.padding,
                                  window_size))

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'num_clusters': self.num_clusters,
            'pool_size': self.pool_size,
            'strides': self.strides,
            'padding': self.padding,
            'p_inits': self.p_inits,
            'p_min': self.p_min,
            'p_max': self.p_max,
            'm': self.m,
            'fzool_type': self.fzool_type,
        })
        return config
