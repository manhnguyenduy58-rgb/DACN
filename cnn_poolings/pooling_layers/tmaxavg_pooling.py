import tensorflow as tf


class TMaxAvgPooling2D(tf.keras.layers.Layer):
    def __init__(self, pool_size=(2, 2), strides=None, k=2, threshold=0.0, **kwargs):
        super(TMaxAvgPooling2D, self).__init__(**kwargs)
        self.pool_size = pool_size
        self.strides = strides if strides is not None else pool_size
        self.k = k
        self.threshold = threshold

    def call(self, inputs):
        input_shape = tf.shape(inputs)
        batch_size, h, w, c = input_shape[0], input_shape[1], input_shape[2], input_shape[3]

        # Step 1: Extract patches
        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, self.pool_size[0], self.pool_size[1], 1],
            strides=[1, self.strides[0], self.strides[1], 1],
            rates=[1, 1, 1, 1],
            padding='VALID'
        )

        out_h = tf.shape(patches)[1]
        out_w = tf.shape(patches)[2]
        patch_area = self.pool_size[0] * self.pool_size[1]

        # Step 2: Reshape to (B, out_h, out_w, patch_area, C), then move the patch axis
        # last so that tf.math.top_k -- which always operates on the final axis --
        # ranks entries within the window rather than across channels.
        patches = tf.reshape(patches, (batch_size, out_h, out_w, patch_area, c))
        patches = tf.transpose(patches, [0, 1, 2, 4, 3])  # (B, out_h, out_w, C, patch_area)

        # Step 3: Top-k values within each window
        top_k_values = tf.math.top_k(patches, k=self.k, sorted=False).values  # (B, out_h, out_w, C, k)

        # Step 4: Per-position condition -- all top-k values exceed the threshold
        condition = tf.reduce_all(top_k_values > self.threshold, axis=-1)  # (B, out_h, out_w, C)

        # Step 5: Max, and the average of the Top-K responses (Section 2.1)
        max_pool = tf.reduce_max(patches, axis=-1)          # (B, out_h, out_w, C)
        top_k_avg = tf.reduce_mean(top_k_values, axis=-1)   # (B, out_h, out_w, C)

        # Step 6: Keep the max where the condition holds, else fall back to the Top-K average
        pooled = tf.where(condition, max_pool, top_k_avg)

        return pooled

    def get_config(self):
        config = super().get_config()
        config.update({
            'pool_size': self.pool_size,
            'strides': self.strides,
            'k': self.k,
            'threshold': self.threshold,
        })
        return config
