import tensorflow as tf


class FixedFuzzyPooling2D(tf.keras.layers.Layer):
    def __init__(self, pool_size=(2, 2), strides=(2, 2), **kwargs):
        super(FixedFuzzyPooling2D, self).__init__(**kwargs)
        self.pool_size = pool_size
        self.strides = strides

        # 논문 기준 상수값
        self.rmax = 6.0
        self.c = 1.0
        self.d = 3.0
        self.a = 1.5
        self.m = 3.0
        self.b = 4.5
        self.r = 3.0
        self.q = 4.5

    def call(self, inputs):
        batch_size, H, W, C = tf.unstack(tf.shape(inputs))

        # 패치 추출
        patches = tf.image.extract_patches(
            images=inputs,
            sizes=(1, self.pool_size[0], self.pool_size[1], 1),
            strides=(1, self.strides[0], self.strides[1], 1),
            rates=(1, 1, 1, 1),
            padding='VALID'
        )

        K = self.pool_size[0] * self.pool_size[1]
        out_H = tf.shape(patches)[1]
        out_W = tf.shape(patches)[2]

        # extract_patches lays the last axis out as (patch_position, channel) with the
        # channel varying fastest, so reshape to (..., K, C) first, then transpose into
        # the (N, out_H, out_W, C, K) layout used below.
        patches = tf.reshape(patches, (batch_size, out_H, out_W, K, C))
        patches = tf.transpose(patches, [0, 1, 2, 4, 3])

        # ------------------------
        # 삼각형 소속도 함수 정의
        # ------------------------
        def μ1(x):
            return tf.clip_by_value(tf.where(x < self.c, 1.0,
                      tf.where(x <= self.d, (self.d - x) / (self.d - self.c), 0.0)), 0.0, 1.0)

        def μ2(x):
            return tf.clip_by_value(tf.where(x <= self.a, 0.0,
                      tf.where(x <= self.m, (x - self.a) / (self.m - self.a),
                      tf.where(x < self.b, (self.b - x) / (self.b - self.m), 0.0))), 0.0, 1.0)

        def μ3(x):
            return tf.clip_by_value(tf.where(x < self.r, 0.0,
                      tf.where(x <= self.q, (x - self.r) / (self.q - self.r), 1.0)), 0.0, 1.0)

        # [0, rmax] 정규화
        patches = tf.clip_by_value(patches, 0.0, self.rmax)

        # 소속도 계산 (N, H, W, C, K)
        m1 = μ1(patches)
        m2 = μ2(patches)
        m3 = μ3(patches)

        # S-norm (fuzzy sum) 계산
        s1 = tf.reduce_sum(m1, axis=-1)  # (N, H, W, C)
        s2 = tf.reduce_sum(m2, axis=-1)
        s3 = tf.reduce_sum(m3, axis=-1)

        scores = tf.stack([s1, s2, s3], axis=-1)  # (N, H, W, C, 3)
        best_index = tf.argmax(scores, axis=-1)  # (N, H, W, C)

        # 최댓값에 해당하는 소속도 선택
        membership = tf.stack([m1, m2, m3], axis=-1)  # (N, H, W, C, K, 3)
        membership = tf.transpose(membership, [0,1,2,3,5,4])  # (N, H, W, C, 3, K)

        best_mask = tf.one_hot(best_index, depth=3)  # (N, H, W, C, 3)
        best_mask = tf.expand_dims(best_mask, axis=-1)  # (N, H, W, C, 3, 1)

        selected_membership = tf.reduce_sum(membership * best_mask, axis=4)  # (N, H, W, C, K)

        # CoG (가중 평균) → (N, H, W, C)
        numerator = tf.reduce_sum(selected_membership * patches, axis=-1)
        denominator = tf.reduce_sum(selected_membership, axis=-1) + 1e-6
        pooled = numerator / denominator

        return pooled

    def compute_output_shape(self, input_shape):
        h = (input_shape[1] - self.pool_size[0]) // self.strides[0] + 1
        w = (input_shape[2] - self.pool_size[1]) // self.strides[1] + 1
        return (input_shape[0], h, w, input_shape[3])
