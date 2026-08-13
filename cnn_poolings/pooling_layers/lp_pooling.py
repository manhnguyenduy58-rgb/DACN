import tensorflow as tf
from tensorflow.keras.layers import Layer

from .constraints import ScalarClip


class LpPooling2D(Layer):
    """
    Generalized-mean (Lp) pooling baseline with a single, trainable exponent p
    (paper Eq. 2 / Section 4.1: "Lp: generalized-mean pooling with learnable p [21]").
    """
    def __init__(self, pool_size=(2, 2), strides=None, padding='VALID', p=2.0,
                 p_min=1e-2, p_max=1e2, trainable_p=True, **kwargs):
        """
        pool_size: 윈도우 크기
        strides: 이동 간격 (None이면 pool_size와 동일)
        padding: 'VALID' 또는 'SAME'
        p: Lp-norm의 초기 p 값 (학습 가능)
        """
        super(LpPooling2D, self).__init__(**kwargs)
        self.pool_size = pool_size
        self.strides = strides if strides is not None else pool_size
        self.padding = padding.upper()
        self.p_init = p
        self.p_min = p_min
        self.p_max = p_max
        self.trainable_p = trainable_p

    def build(self, input_shape):
        self.p = self.add_weight(
            name='p',
            shape=(),
            initializer=tf.keras.initializers.Constant(self.p_init),
            trainable=self.trainable_p,
            constraint=ScalarClip(self.p_min, self.p_max)
        )
        super().build(input_shape)

    def call(self, inputs):
        eps = 1e-6  # 안정성 확보용
        # 1. 절대값 후 p 제곱
        x_abs_pow = tf.pow(tf.abs(inputs) + eps, self.p)
        # 2. 평균 풀링
        pooled = tf.nn.avg_pool2d(
            x_abs_pow,
            ksize=self.pool_size,
            strides=self.strides,
            padding=self.padding
        )
        # 3. p제곱근
        return tf.pow(pooled + eps, 1.0 / self.p)

    def get_config(self):
        config = super(LpPooling2D, self).get_config()
        config.update({
            'pool_size': self.pool_size,
            'strides': self.strides,
            'padding': self.padding,
            'p': self.p_init,
            'p_min': self.p_min,
            'p_max': self.p_max,
            'trainable_p': self.trainable_p,
        })
        return config
