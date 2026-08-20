import tensorflow as tf


class FuzzyPooling2D(tf.keras.layers.Layer):
    def __init__(self, pool_size=(2, 2), strides=(2, 2), num_clusters=3, **kwargs):
        super(FuzzyPooling2D, self).__init__(**kwargs)
        self.pool_size = pool_size
        self.strides = strides
        self.num_clusters = num_clusters

    def build(self, input_shape):
        C = input_shape[-1]
        self.K = self.pool_size[0] * self.pool_size[1]

        # 중심점: mu_raw
        self.mu_raw = self.add_weight(
            shape=(C, self.num_clusters),
            initializer=tf.keras.initializers.RandomUniform(minval=0.3, maxval=0.7),
            trainable=True,
            name="mu_raw"
        )

        # 왼쪽 거리 (mu - a)
        self.delta_l = self.add_weight(
            shape=(C, self.num_clusters),
            initializer="ones",
            trainable=True,
            name="delta_l"
        )

        # 오른쪽 거리 (b - mu)
        self.delta_r = self.add_weight(
            shape=(C, self.num_clusters),
            initializer="ones",
            trainable=True,
            name="delta_r"
        )

        super().build(input_shape)

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        H = tf.shape(inputs)[1]
        W = tf.shape(inputs)[2]
        C = tf.shape(inputs)[3]

        # 패치 추출
        patches = tf.image.extract_patches(
            images=inputs,
            sizes=(1, self.pool_size[0], self.pool_size[1], 1),
            strides=(1, self.strides[0], self.strides[1], 1),
            rates=(1, 1, 1, 1),
            padding='VALID'
        )  # shape: (N, H', W', K*C)

        out_H = tf.shape(patches)[1]
        out_W = tf.shape(patches)[2]

        # extract_patches lays the last axis out as (patch_position, channel) with the
        # channel varying fastest, so it must be reshaped to (..., K, C) and only then
        # transposed to the (..., C, K) layout the rest of this method expects.
        patches = tf.reshape(patches, (batch_size, out_H, out_W, self.K, C))
        patches = tf.transpose(patches, [0, 1, 2, 4, 3])

        # 정규화
        patch_min = tf.reduce_min(patches, axis=-1, keepdims=True)
        patch_max = tf.reduce_max(patches, axis=-1, keepdims=True)
        patches_norm = (patches - patch_min) / (patch_max - patch_min + 1e-6)  # (N, H', W', C, K)

        # (1, 1, 1, C, num_clusters, 1)
        mu = tf.reshape(self.mu_raw, (1, 1, 1, C, self.num_clusters, 1))
        a = mu - tf.nn.softplus(tf.reshape(self.delta_l, (1, 1, 1, C, self.num_clusters, 1)))
        b = mu + tf.nn.softplus(tf.reshape(self.delta_r, (1, 1, 1, C, self.num_clusters, 1)))

        # (N, H', W', C, 1, K)
        patches_exp = tf.expand_dims(patches_norm, axis=-2)

        # 삼각형 소속도 함수 계산
        cond1 = tf.logical_and(a <= patches_exp, patches_exp <= mu)
        cond2 = tf.logical_and(mu < patches_exp, patches_exp <= b)

        mem1 = (patches_exp - a) / (mu - a + 1e-6)
        mem2 = (b - patches_exp) / (b - mu + 1e-6)

        membership = tf.where(cond1, mem1, tf.where(cond2, mem2, tf.zeros_like(patches_exp)))
        membership = tf.clip_by_value(membership, 0.0, 1.0)  # (N, H', W', C, num_clusters, K)

        # fuzzy sum (s-norm) over K
        score = tf.reduce_sum(membership, axis=-1)  # (N, H', W', C, num_clusters)

        # 최대 소속도를 가지는 군집 인덱스
        max_idx = tf.argmax(score, axis=-1)  # (N, H', W', C)

        # one-hot mask → (N, H', W', C, num_clusters)
        max_one_hot = tf.one_hot(max_idx, depth=self.num_clusters, axis=-1)

        # 마스크 적용 후 선택된 membership만 남김
        selected_membership = tf.reduce_sum(membership * tf.expand_dims(max_one_hot, -1), axis=-2)  # (N, H', W', C, K)

        # normalize weights
        weights = selected_membership / (tf.reduce_sum(selected_membership, axis=-1, keepdims=True) + 1e-6)

        # 가중 평균 풀링
        pooled = tf.reduce_sum(weights * patches, axis=-1)  # (N, H', W', C)

        return pooled

    def compute_output_shape(self, input_shape):
        h = (input_shape[1] - self.pool_size[0]) // self.strides[0] + 1
        w = (input_shape[2] - self.pool_size[1]) // self.strides[1] + 1
        return (input_shape[0], h, w, input_shape[3])
