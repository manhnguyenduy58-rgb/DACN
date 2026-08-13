import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from .constraints import ScalarClip


class Pfzooling(Layer):
    def __init__(self, num_clusters=3, pool_size=(2,2), strides=None, padding='VALID',
                 p_inits=None, p_min=1e-4, p_max=1e1,
                 alpha=1.0, beta=1.0, pfzool_type='wavgpf', **kwargs):
        super(Pfzooling, self).__init__(**kwargs)
        self.num_clusters = num_clusters
        self.pool_size = pool_size
        self.strides = strides if strides is not None else pool_size
        self.padding = padding.upper()
        self.p_min = p_min
        self.p_max = p_max
        self.p_inits = p_inits
        self.alpha = alpha
        self.beta = beta
        self.pfzool_type = pfzool_type.lower()

        # 🔥 gamma, beta는 build에서 정의 예정이므로 여기서는 선언만
        self.gamma = None
        self.beta_bn = None

    def build(self, input_shape):
        C = input_shape[-1]

        # p 초기화
        default_p = (self.p_min + self.p_max) / 5.0
        noise = np.random.normal(loc=0.0, scale=0.1, size=self.num_clusters)
        p_init_values = np.clip(default_p + noise, self.p_min, self.p_max) if self.p_inits is None else self.p_inits
        p_raw_init = [(p - self.p_min) / (self.p_max - self.p_min) for p in p_init_values]

        self.p_raw = self.add_weight(
            name='p_raw', shape=(self.num_clusters,),
            initializer=tf.keras.initializers.Constant(p_raw_init),
            trainable=True, constraint=ScalarClip(0.0, 1.0)
        )
        self.centers = self.add_weight(
            name='centers', shape=(self.num_clusters, C),
            initializer='glorot_uniform', trainable=True
        )
        self.eta = self.add_weight(
            name='eta', shape=(self.num_clusters,),
            initializer=tf.keras.initializers.Constant(1.0), trainable=True
        )

        # ✅ 여기서 BN 파라미터를 정의
        self.gamma = self.add_weight(name='gamma', shape=(C,), initializer='ones', trainable=True)
        self.beta_bn = self.add_weight(name='beta_bn', shape=(C,), initializer='zeros', trainable=True)

        super().build(input_shape)

    def call(self, inputs, training=None):
        eps = 1e-6
        B, H, W, C = tf.shape(inputs)[0], tf.shape(inputs)[1], tf.shape(inputs)[2], tf.shape(inputs)[3]

        # ----- 퍼지 계산 (membership u, typicality t, weight w) -----
        x_reshaped = tf.reshape(inputs, [B, H*W, C])
        x_exp = tf.expand_dims(x_reshaped, 2)
        centers_exp = tf.reshape(self.centers, [1, 1, self.num_clusters, C])
        dists = tf.reduce_sum(tf.square(x_exp - centers_exp), axis=-1) + eps

        inv_dists = 1.0 / dists
        u = inv_dists / tf.reduce_sum(inv_dists, axis=-1, keepdims=True)
        m = 2.0
        power = 1.0 / (m - 1.0)
        eta = tf.reshape(self.eta, [1,1,self.num_clusters])
        t = 1.0 / (1.0 + tf.pow(dists/eta, power))
        w = tf.pow(u, self.alpha) * tf.pow(t, self.beta)
        w = tf.reshape(w, [B,H,W,self.num_clusters])

        p_k = self.p_min + self.p_raw * (self.p_max - self.p_min)
        if self.pfzool_type == 'wavgpf':
            p_map = tf.reduce_sum(w * tf.reshape(p_k, (1,1,1,-1)), axis=-1, keepdims=True)
        else:
            idx = tf.argmax(w, axis=-1)
            hard = tf.one_hot(idx, depth=self.num_clusters)
            p_map = tf.reduce_sum(hard * tf.reshape(p_k, (1,1,1,-1)), axis=-1, keepdims=True)

        # ----- Lp Pooling -----
        x_abs = tf.abs(inputs) + eps
        x_pow = tf.pow(x_abs, p_map)
        pooled = tf.nn.avg_pool2d(x_pow, ksize=self.pool_size, strides=self.strides, padding=self.padding)
        p_map_pooled = tf.nn.avg_pool2d(p_map, ksize=self.pool_size, strides=self.strides, padding=self.padding)
        output = tf.pow(pooled + eps, 1.0 / p_map_pooled)

        # ----- Batch Normalization 기능 -----
        mean, var = tf.nn.moments(output, axes=[0,1,2])  # 채널별 mean/var
        output_norm = (output - mean) / tf.sqrt(var + 1e-5)
        output_bn = self.gamma * output_norm + self.beta_bn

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
            'alpha': self.alpha,
            'beta': self.beta,
            'pfzool_type': self.pfzool_type
        })
        return config
