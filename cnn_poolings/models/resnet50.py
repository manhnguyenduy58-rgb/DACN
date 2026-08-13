import tensorflow as tf

from ..pooling_layers import (
    LpPooling2D,
    TMaxAvgPooling2D,
    FuzzyPooling2D,
    FixedFuzzyPooling2D,
    Fzooling,
    Pzooling,
    Pfzooling,
)


def create_resnet50(input_shape, num_classes,
                    num_clusters=3,
                    pool_type='max',
                    fzool_type='None',
                    pzool_type='None',
                    pfzool_type='None',
                    m=2.0,
                    pool_size=(3,3),
                    strides=(2,2)):
    # 풀링 선택 함수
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
            return Fzooling(num_clusters=num_clusters, fzool_type=fzool_type, m=m, pool_size=pool_size, strides=strides)
        elif pool_type == 'pzool':
            return Pzooling(num_clusters=num_clusters, pzool_type=pzool_type, pool_size=pool_size, strides=strides)
        elif pool_type == 'pfzool':
            return Pfzooling(num_clusters=num_clusters, pfzool_type=pfzool_type, pool_size=pool_size, strides=strides)
        else:
            raise ValueError(f"Unsupported pool_type: {pool_type}")

    # 입력
    inputs = tf.keras.Input(shape=input_shape)

    # Conv1 (7x7 stride2)
    x = tf.keras.layers.Conv2D(64, (7,7), strides=(2,2), padding='same', activation='relu')(inputs)
    # 논문에서는 batch norm, relu, etc. 포함이지만 단순화 가능
    x = get_pooling_layer()(x)  # 첫 풀링을 교체 가능하게 적용

    # 이후는 keras applications로 구현된 resnet50 블록 사용
    base_resnet = tf.keras.applications.ResNet50(
        include_top=False,
        weights=None,
        input_shape=input_shape,
        pooling=None
    )
    # base_resnet은 Conv1~Conv5_x까지 정의되어 있으므로, 앞단 교체 위해 functional 사용
    x = base_resnet(x, training=True)

    # Global Average Pooling + FC
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs, x)
    return model
