import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from .constraints import ScalarClip


class Pzooling(Layer):
    def __init__(self, num_clusters=3, pool_size=(2, 2), strides=None, padding='VALID',
                 p_inits=None, p_min=1e-4, p_max=1e1, pzool_type='wavgp', **kwargs):
        super(Pzooling, self).__init__(**kwargs)
        self.num_clusters = num_clusters
        self.pool_size = pool_size
        self.strides = strides if strides is not None else pool_size
        self.padding = padding.upper()
        self.p_min = p_min
        self.p_max = p_max
        self.p_inits = p_inits
        self.pzool_type = pzool_type.lower()  # 'wavgp' or 'maxp'

    def build(self, input_shape):
        C = input_shape[-1]

        # p 초기값
        default_p = (self.p_min + self.p_max) / 5.0
        noise = np.random.normal(loc=0.0, scale=0.1, size=self.num_clusters)
        p_init_values = np.clip(default_p + noise, self.p_min, self.p_max) if self.p_inits is None else self.p_inits
        p_raw_init = [(p - self.p_min) / (self.p_max - self.p_min) for p in p_init_values]

        # 학습 가능한 p_raw
        self.p_raw = self.add_weight(
            name='p_raw', shape=(self.num_clusters,),
            initializer=tf.keras.initializers.Constant(p_raw_init),
            trainable=True, constraint=ScalarClip(0.0, 1.0)
        )

        # 클러스터 중심
        self.centers = self.add_weight(
            name='centers', shape=(self.num_clusters, C),
            initializer='glorot_uniform', trainable=True
        )

        # PCM용 스케일 파라미터 η_k
        self.eta = self.add_weight(
            name='eta', shape=(self.num_clusters,),
            initializer=tf.keras.initializers.Constant(1.0),
            trainable=True
        )

        # 🔥 BN용 파라미터 (출력 채널 수 기준)
        self.gamma = self.add_weight(name='gamma', shape=(C,), initializer='ones', trainable=True)
        self.beta = self.add_weight(name='beta', shape=(C,), initializer='zeros', trainable=True)

        super().build(input_shape)

    def call(self, inputs):
        eps = 1e-6
        B, H, W, C = tf.shape(inputs)[0], tf.shape(inputs)[1], tf.shape(inputs)[2], tf.shape(inputs)[3]

        # --- 1. PCM 기반 Typicality 계산 ---
        x_reshaped = tf.reshape(inputs, [B, H * W, C])
        x_exp = tf.expand_dims(x_reshaped, 2)  # (B, HW, 1, C)
        centers_exp = tf.reshape(self.centers, [1, 1, self.num_clusters, C])
        dists = tf.reduce_sum(tf.square(x_exp - centers_exp), axis=-1) + eps  # (B, HW, K)

        eta = tf.reshape(self.eta, [1, 1, self.num_clusters])
        m = 2.0  # fuzzifier
        power = 1.0 / (m - 1.0)
        memberships = 1.0 / (1.0 + tf.pow(dists / eta, power))
        memberships = tf.reshape(memberships, [B, H, W, self.num_clusters])

        # --- 2. p_k 계산 ---
        p_k = self.p_min + self.p_raw * (self.p_max - self.p_min)

        # --- 3. pzool_type에 따른 p_map 계산 ---
        if self.pzool_type == 'wavgp':
            p_map = tf.reduce_sum(memberships * tf.reshape(p_k, (1, 1, 1, -1)), axis=-1, keepdims=True)
        elif self.pzool_type == 'maxp':
            membership_argmax = tf.argmax(memberships, axis=-1)
            hard_memberships = tf.one_hot(membership_argmax, depth=self.num_clusters)
            p_map = tf.reduce_sum(hard_memberships * tf.reshape(p_k, (1, 1, 1, -1)), axis=-1, keepdims=True)
        else:
            raise ValueError(f"Unknown pzool_type '{self.pzool_type}'")

        # --- 4. Lp Pooling ---
        x_abs = tf.abs(inputs) + eps
        x_pow = tf.pow(x_abs, p_map)
        pooled = tf.nn.avg_pool2d(x_pow, ksize=self.pool_size, strides=self.strides, padding=self.padding)
        p_map_pooled = tf.nn.avg_pool2d(p_map, ksize=self.pool_size, strides=self.strides, padding=self.padding)
        output = tf.pow(pooled + eps, 1.0 / p_map_pooled)

        # --- 5. BN ---
        mean, var = tf.nn.moments(output, axes=[0, 1, 2])
        output_norm = (output - mean) / tf.sqrt(var + 1e-5)
        output_bn = self.gamma * output_norm + self.beta

        return output_bn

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
            'pzool_type': self.pzool_type,
        })
        return config
