import tensorflow as tf
from tensorflow.keras.layers import Layer


class FuzzyPooling2D_FP(Layer):
    """
    'FP' baseline: the FP-CNN pooling operator [37], as summarized in the paper
    (Section 2.2): each pooling region computes a fuzzy membership mu from local
    feature intensities and aggregates responses as mu * max + (1 - mu) * avg.

    mu is derived per region/channel as how close the region's average sits to its
    maximum: mu = (max - avg) / (max - min + eps). A peaked window (avg close to
    min, i.e. a dominant local maximum) yields mu -> 1 (favors max); a flat window
    (avg close to max) yields mu -> 0 (favors avg).
    """
    def __init__(self, num_clusters=3, pool_size=(2, 2), strides=(2, 2), **kwargs):
        super().__init__(**kwargs)
        self.num_clusters = num_clusters  # kept for API/config compatibility; unused here
        self.pool_size = pool_size
        self.strides = strides

    def call(self, inputs):
        eps = 1e-6
        max_pool = tf.nn.max_pool2d(inputs, ksize=self.pool_size, strides=self.strides, padding='VALID')
        avg_pool = tf.nn.avg_pool2d(inputs, ksize=self.pool_size, strides=self.strides, padding='VALID')
        min_pool = -tf.nn.max_pool2d(-inputs, ksize=self.pool_size, strides=self.strides, padding='VALID')

        mu = (max_pool - avg_pool) / (max_pool - min_pool + eps)
        mu = tf.clip_by_value(mu, 0.0, 1.0)

        return mu * max_pool + (1.0 - mu) * avg_pool

    def compute_output_shape(self, input_shape):
        h = (input_shape[1] - self.pool_size[0]) // self.strides[0] + 1
        w = (input_shape[2] - self.pool_size[1]) // self.strides[1] + 1
        return (input_shape[0], h, w, input_shape[3])
