"""
Non-FCM controls (PROMPT.md section 4b).

Every mechanism in MECHANISMS.md adds capacity, and M1/M2 sit closer to attention
and learned downsampling than to pooling.  An arm that wins without these controls
licenses the claim "this architecture is better", not "FCM pooling is better".
The two controls that are not just a flag on DFKMPooling live here:

  SEAvgPooling2D        literature control -- average pooling plus a standard
                        squeeze-and-excitation block, no FCM anywhere.  Answers:
                        does channel recalibration alone explain the gain?
  ConvPooling2D         learned downsampling at the same budget.  Answers: is it
                        enough to put ANY trainable parameters at this position?

Budget matching is the caller's job and has to be reported, not assumed: the SE
reduction ratio and `depthwise` are exposed precisely so an arm can be matched to
M1's 2KC or M2's K|Omega| parameters.  Both numbers go into every CSV row.
"""
import tensorflow as tf
from tensorflow.keras.layers import Layer


class SEAvgPooling2D(Layer):
    """Average pooling followed by squeeze-and-excitation (Hu et al., 2018)."""

    def __init__(self, pool_size=(2, 2), strides=None, padding='VALID',
                 reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.pool_size = tuple(pool_size)
        self.strides = tuple(strides) if strides is not None else tuple(pool_size)
        self.padding = padding.upper()
        self.reduction = reduction

    def build(self, input_shape):
        C = int(input_shape[-1])
        hidden = max(C // self.reduction, 1)
        self.w_down = self.add_weight(name='w_down', shape=(C, hidden),
                                      initializer='glorot_uniform', trainable=True)
        self.b_down = self.add_weight(name='b_down', shape=(hidden,),
                                      initializer='zeros', trainable=True)
        self.w_up = self.add_weight(name='w_up', shape=(hidden, C),
                                    initializer='glorot_uniform', trainable=True)
        self.b_up = self.add_weight(name='b_up', shape=(C,),
                                    initializer='zeros', trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        pooled = tf.nn.avg_pool2d(inputs, ksize=self.pool_size, strides=self.strides,
                                  padding=self.padding)
        s = tf.reduce_mean(pooled, axis=[1, 2])                       # squeeze
        s = tf.nn.relu(tf.matmul(s, self.w_down) + self.b_down)
        s = tf.sigmoid(tf.matmul(s, self.w_up) + self.b_up)           # excite
        return pooled * s[:, None, None, :]

    def get_config(self):
        config = super().get_config().copy()
        config.update({'pool_size': self.pool_size, 'strides': self.strides,
                       'padding': self.padding, 'reduction': self.reduction})
        return config


class ConvPooling2D(Layer):
    """
    Strided convolution in place of pooling -- learned downsampling.

    `depthwise=True` costs |Omega| * C parameters instead of |Omega| * C^2, which
    is the setting that can actually be budget-matched against M2 (K * |Omega| per
    layer); the full convolution is reported alongside as the unmatched, more
    expressive reference.
    """

    def __init__(self, pool_size=(2, 2), strides=None, padding='VALID',
                 depthwise=False, activation=None, **kwargs):
        super().__init__(**kwargs)
        self.pool_size = tuple(pool_size)
        self.strides = tuple(strides) if strides is not None else tuple(pool_size)
        self.padding = padding.upper()
        self.depthwise = depthwise
        self.activation = activation

    def build(self, input_shape):
        C = int(input_shape[-1])
        common = dict(kernel_size=self.pool_size, strides=self.strides,
                      padding=self.padding.lower(), activation=self.activation)
        self.conv = (tf.keras.layers.DepthwiseConv2D(depth_multiplier=1, **common)
                     if self.depthwise
                     else tf.keras.layers.Conv2D(filters=C, **common))
        self.conv.build(input_shape)
        super().build(input_shape)

    def call(self, inputs):
        return self.conv(inputs)

    def get_config(self):
        config = super().get_config().copy()
        config.update({'pool_size': self.pool_size, 'strides': self.strides,
                       'padding': self.padding, 'depthwise': self.depthwise,
                       'activation': self.activation})
        return config
