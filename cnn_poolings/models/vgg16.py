import tensorflow as tf

from ..pooling_layers import (
    LpPooling2D,
    TMaxAvgPooling2D,
    FuzzyPooling2D,
    FixedFuzzyPooling2D,
    Fzooling,
    Pzooling,
    Pfzooling,
    FuzzyPooling2D_FP,
    AdaptiveKFzoolingV2,
)


def create_vgg16(input_shape, num_classes,
                 num_clusters=3,
                 pool_type='max',
                 fzool_type='None',
                 pzool_type='None',
                 pfzool_type='None',
                 m=2.0,
                 batch_norm=False,
                 pool_size=(2,2),
                 strides=(2,2),
                 k_min=2,
                 k_max=10,
                 temperature=1.0):

    def get_pooling_layer():
        if pool_type == 'avg':
            return tf.keras.layers.AveragePooling2D(pool_size=pool_size, strides=strides)
        elif pool_type == 'max':
            return tf.keras.layers.MaxPooling2D(pool_size=pool_size, strides=strides)
        elif pool_type == 'lp':
            return LpPooling2D(pool_size=pool_size, strides=strides, p=2.0)
        elif pool_type == 'tmaxavg':
            return TMaxAvgPooling2D(pool_size=pool_size, strides=strides)
        elif pool_type == 'fuzzy':
            return FuzzyPooling2D(pool_size=pool_size, strides=strides, num_clusters=num_clusters)
        elif pool_type == 'fixedfuzzy':
            return FixedFuzzyPooling2D(pool_size=pool_size, strides=strides)
        elif pool_type == 'fzool':
            return Fzooling(num_clusters=num_clusters, fzool_type=fzool_type, m=m,
                            pool_size=pool_size, strides=strides)
        elif pool_type == 'pzool':
            return Pzooling(num_clusters=num_clusters, pzool_type=pzool_type,
                            pool_size=pool_size, strides=strides)
        elif pool_type == 'pfzool':
            return Pfzooling(num_clusters=num_clusters, pfzool_type=pfzool_type,
                             pool_size=pool_size, strides=strides)
        elif pool_type == 'fp':
            return FuzzyPooling2D_FP(num_clusters=num_clusters,
                                     pool_size=pool_size, strides=strides)
        elif pool_type == 'adaptivek':
            # Each stage gets its own layer instance, so each learns its own K.
            # q = 2/(m-1) with a fixed q, no input normalisation and a per-layer
            # mask is exactly the old AdaptiveKFzooling (verified bit-identical).
            return AdaptiveKFzoolingV2(k_min=k_min, k_max=k_max,
                                       fzool_type=fzool_type if fzool_type in ('wavgf', 'maxf') else 'wavgf',
                                       q_init=2.0 / (m - 1.0), learnable_q=False,
                                       mask_mode='layer', normalize_input=False,
                                       temperature=temperature,
                                       pool_size=pool_size, strides=strides)
        else:
            raise ValueError(f"Unsupported pool_type: {pool_type}")

    layers = [
        # 🔹 여기서 input_shape 지정
        tf.keras.layers.Resizing(224, 224, input_shape=input_shape),

        # Block 1
        tf.keras.layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        get_pooling_layer(),
        tf.keras.layers.BatchNormalization() if batch_norm else None,

        # Block 2
        tf.keras.layers.Conv2D(128, (3,3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(128, (3,3), padding='same', activation='relu'),
        get_pooling_layer(),
        tf.keras.layers.BatchNormalization() if batch_norm else None,

        # Block 3
        tf.keras.layers.Conv2D(256, (3,3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(256, (3,3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(256, (3,3), padding='same', activation='relu'),
        get_pooling_layer(),
        tf.keras.layers.BatchNormalization() if batch_norm else None,

        # Block 4
        tf.keras.layers.Conv2D(512, (3,3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(512, (3,3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(512, (3,3), padding='same', activation='relu'),
        get_pooling_layer(),
        tf.keras.layers.BatchNormalization() if batch_norm else None,

        # Block 5
        tf.keras.layers.Conv2D(512, (3,3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(512, (3,3), padding='same', activation='relu'),
        tf.keras.layers.Conv2D(512, (3,3), padding='same', activation='relu'),
        get_pooling_layer(),
        tf.keras.layers.BatchNormalization() if batch_norm else None,

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(4096, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(4096, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax'),
    ]

    layers = [l for l in layers if l is not None]
    model = tf.keras.Sequential(layers)
    return model
