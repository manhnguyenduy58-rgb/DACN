import time
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau
import numpy as np
import tensorflow as tf

from .models import create_lenet5, create_alexnet, create_vgg16


def measure_inference_time_per_batch(
    x, y, splits, pooling,
    cnn_model='lenet5',
    fzooling=None, pzooling=None, pfzooling=None, num_clusters=None, m=2.0,
    batch_norm=False,
    epochs=100,
    batch_size=32,
    patience=3
):
    """
    각 fold마다 학습을 진행한 뒤,
    평가 데이터셋(val 또는 test)에 대해
    '배치당 평균 추론 시간(초)'을 측정하는 함수.
    """

    # Section 4.1: K defaults to the number of classes unless overridden.
    resolved_num_clusters = num_clusters if num_clusters is not None else y.shape[1]

    time_per_batch_list = []

    # splits 길이에 따라 kfold인지 holdout인지 구분
    kfold_mode = len(splits) > 1

    for fold, data in enumerate(splits, 1):
        (x_train, y_train), (x_val, y_val), (x_test, y_test) = data

        print(f"[Fold {fold}] {pooling.upper()} Pooling")
        if fzooling is not None:
            print(f"  Fzooling: {fzooling.upper()}")
        if pzooling is not None:
            print(f"  Pzooling: {pzooling.upper()}")
        if pfzooling is not None:
            print(f"  Pfzooling: {pfzooling.upper()}")

        # ---------------------------
        # 데이터셋 구성
        # ---------------------------
        train_ds = (
            tf.data.Dataset
            .from_tensor_slices((x_train, y_train))
            .batch(batch_size)
            .prefetch(1)
        )
        val_ds = (
            tf.data.Dataset
            .from_tensor_slices((x_val, y_val))
            .batch(batch_size)
            .prefetch(1)
        )

        # ---------------------------
        # 모델 생성
        # ---------------------------
        if cnn_model == 'lenet5':
            model = create_lenet5(
                input_shape=x.shape[1:],
                pool_type=pooling,
                fzool_type=fzooling,
                pzool_type=pzooling,
                pfzool_type=pfzooling,
                m=m,
                batch_norm=batch_norm,
                num_clusters=resolved_num_clusters,
                num_classes=y.shape[1]
            )
        elif cnn_model == 'alexnet':
            model = create_alexnet(
                input_shape=x.shape[1:],
                pool_type=pooling,
                fzool_type=fzooling,
                pzool_type=pzooling,
                pfzool_type=pfzooling,
                m=m,
                batch_norm=batch_norm,
                num_clusters=resolved_num_clusters,
                num_classes=y.shape[1]
            )
        elif cnn_model == 'vgg16':
            model = create_vgg16(
                input_shape=x.shape[1:],
                pool_type=pooling,
                fzool_type=fzooling,
                pzool_type=pzooling,
                pfzool_type=pfzooling,
                m=m,
                batch_norm=batch_norm,
                num_clusters=resolved_num_clusters,
                num_classes=y.shape[1]
            )
        else:
            raise ValueError(f"Unknown cnn_model: {cnn_model}")

        model.compile(
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.25),
            optimizer=Adam(learning_rate=4e-4),
            metrics=['accuracy']
        )

        # model.summary()

        # ---------------------------
        # 콜백
        # ---------------------------
        callbacks = [
            ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=patience,
                              cooldown=4, min_lr=1e-12, verbose=1)
        ]

        # ---------------------------
        # 학습
        # ---------------------------
        '''
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=1,
            callbacks=callbacks,
            verbose=1
        )
        '''
        # ---------------------------
        # 추론 시간 측정용 데이터셋 선택
        # ---------------------------
        if kfold_mode:
            # k-fold 모드: val_ds를 추론 시간 측정 대상으로 사용
            eval_ds = val_ds
        else:
            # hold-out 모드: 별도의 test_ds를 사용
            test_ds = (
                tf.data.Dataset
                .from_tensor_slices((x_test, y_test))
                .batch(batch_size)
                .prefetch(1)
            )
            eval_ds = test_ds

        # ---------------------------
        # 배치당 추론 시간 측정
        # ---------------------------
        # GPU를 사용할 경우 첫 몇 배치가 warm-up이 될 수 있으므로,
        # 엄밀하게 하려면 별도 warm-up 루프를 두고 여기서는 본 측정만 수행해도 됨.
        num_batches = 0

        # 그래프 실행을 위해 model.predict 대신 직접 forward 호출
        start = time.perf_counter()
        for batch_x, _ in eval_ds:
            _ = model(batch_x, training=False)
            num_batches += 1
        end = time.perf_counter()

        total_inference_time = end - start
        avg_time_per_batch = total_inference_time / max(num_batches, 1)

        print(f"[Fold {fold}] batches: {num_batches}, "
              f"total inference time: {total_inference_time:.6f} s, "
              f"avg per batch: {avg_time_per_batch:.6f} s")

        time_per_batch_list.append(avg_time_per_batch)

    # folds 전체에 대한 요약 통계
    results = {
        'time_per_batch_mean': float(np.mean(time_per_batch_list)),
        'time_per_batch_std': float(np.std(time_per_batch_list)),
        'time_per_batch_all': time_per_batch_list,
        'batch_size': batch_size
    }
    return results
