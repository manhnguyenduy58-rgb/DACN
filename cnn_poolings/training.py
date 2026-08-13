from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau
from sklearn.metrics import accuracy_score, fbeta_score
import numpy as np
import tensorflow as tf

from .models import create_lenet5, create_alexnet, create_vgg16
from .callbacks import TemperatureAnnealing, AdaptiveKMonitor, freeze_adaptive_k


def evaluate_with_cv_metrics_using_splits(
    x, y, splits, pooling,
    cnn_model='lenet5',
    fzooling=None, pzooling=None, pfzooling=None, num_clusters=None, m=2.0,
    batch_norm=False,
    epochs=100,
    batch_size=32,
    patience=3,
    k_min=2, k_max=10, temperature=1.0,
    anneal_temperature=True, t_end=0.1, freeze_k_at_eval=True
):
    acc_scores, f1_scores = [], []
    k_frozen_per_fold, k_history_per_fold = [], []

    # Section 4.1: "Unless otherwise noted, the number of clusters K in Mavg/Mmax
    # is set equal to the number of classes for the dataset."
    resolved_num_clusters = num_clusters if num_clusters is not None else y.shape[1]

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
        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(batch_size).prefetch(1)
        val_ds   = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size).prefetch(1)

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
                num_classes=y.shape[1],
                k_min=k_min, k_max=k_max, temperature=temperature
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
                num_classes=y.shape[1],
                k_min=k_min, k_max=k_max, temperature=temperature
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
                num_classes=y.shape[1],
                k_min=k_min, k_max=k_max, temperature=temperature
            )
        else:
            raise ValueError(f"Unknown cnn_model: {cnn_model}")

        model.compile(
            loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.25),
            optimizer=Adam(learning_rate=4e-4),
            metrics=['accuracy']
        )

        model.summary()

        # ---------------------------
        # 콜백
        # ---------------------------
        # Section 4.1: Adam lr=4e-4, decaying by 0.1 on plateaus, trained for a fixed
        # 100 epochs (no early stopping; divergent runs are instead discarded and
        # retried, see run_repeated_holdout in this module).
        callbacks = [
            ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=patience, cooldown=4, min_lr=1e-12, verbose=1)
        ]

        # Adaptive-K: anneal the soft-mask temperature 1.0 -> t_end over training
        # (curriculum), and log the per-layer entropy/cluster budget each epoch.
        k_monitor = None
        if pooling == 'adaptivek':
            if anneal_temperature:
                callbacks.append(TemperatureAnnealing(t_start=temperature, t_end=t_end, epochs=epochs))
            k_monitor = AdaptiveKMonitor()
            callbacks.append(k_monitor)

        # ---------------------------
        # 학습
        # ---------------------------
        history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

        # Section 1.4(c): "adaptive while training, static while deploying" --
        # round K(t) from the training-set EMA and bake it in before evaluating.
        if pooling == 'adaptivek' and freeze_k_at_eval:
            print("[adaptive-K] freezing K for inference")
            k_frozen_per_fold.append(freeze_adaptive_k(model))
        if k_monitor is not None:
            k_history_per_fold.append(k_monitor.history)

        # ---------------------------
        # 평가
        # ---------------------------
        if kfold_mode:
            # kfold일 때는 val_ds가 fold별 테스트 역할
            y_pred = model.predict(val_ds, batch_size=batch_size, verbose=1)
            y_true_labels = np.argmax(y_val, axis=1)
        else:
            # holdout일 때는 별도의 test_ds 사용
            test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(batch_size).prefetch(1)
            y_pred = model.predict(test_ds, batch_size=batch_size, verbose=1)
            y_true_labels = np.argmax(y_test, axis=1)

        y_pred_labels = np.argmax(y_pred, axis=1)

        acc_scores.append(accuracy_score(y_true_labels, y_pred_labels))
        f1_scores.append(fbeta_score(y_true_labels, y_pred_labels, beta=1, average='weighted'))

        print(f"Fold {fold} 완료")
#        break


    metrics = {
        'Acc_m': np.mean(acc_scores) * 100,
        'Acc_s': np.std(acc_scores) * 100,
        'F1_m': np.mean(f1_scores) * 100,
        'F1_s': np.std(f1_scores) * 100,
        'Accs': acc_scores,
        'F1s': f1_scores,
        'history': history.history,
    }
    if k_frozen_per_fold:
        metrics['K_frozen'] = k_frozen_per_fold
    if k_history_per_fold:
        metrics['K_history'] = k_history_per_fold
    return metrics


def is_converged_run(metrics, num_classes, chance_multiplier=1.5):
    """
    Heuristic convergence check for the repeated hold-out protocol (Section 4.1):
    a run is discarded as diverged/unstable if training produced NaN/Inf loss, or
    if final validation accuracy never rose meaningfully above random chance.
    """
    history = metrics.get('history', {})
    val_loss = history.get('val_loss', [])
    val_acc = history.get('val_accuracy', [])
    if not val_loss or not val_acc:
        return False
    if any(np.isnan(v) or np.isinf(v) for v in val_loss):
        return False
    chance = chance_multiplier / num_classes
    return val_acc[-1] >= chance


def run_repeated_holdout(
    x, y, get_data_splits_fn, split, pooling,
    n_converged=10,
    max_attempts=30,
    cnn_model='lenet5',
    fzooling=None, pzooling=None, pfzooling=None, num_clusters=None, m=2.0,
    batch_norm=False,
    epochs=100,
    batch_size=32,
    patience=3
):
    """
    Section 4.1, "Repeated HO with convergence filtering": for a given
    (dataset, backbone, pooling) configuration, draw independent random hold-out
    partitions and train until `n_converged` converged runs are collected (10 for
    Experiment 1, 5 for Experiment 2). Runs that diverge are discarded and retried
    with a new random split.
    """
    num_classes = y.shape[1]
    converged_runs = []
    attempts = 0

    while len(converged_runs) < n_converged and attempts < max_attempts:
        attempts += 1
        splits = get_data_splits_fn(x, y, split=split, random_state=None)  # fresh random split each attempt

        run_metrics = evaluate_with_cv_metrics_using_splits(
            x, y, splits, pooling,
            cnn_model=cnn_model,
            fzooling=fzooling, pzooling=pzooling, pfzooling=pfzooling,
            num_clusters=num_clusters, m=m,
            batch_norm=batch_norm,
            epochs=epochs, batch_size=batch_size, patience=patience
        )

        if is_converged_run(run_metrics, num_classes):
            converged_runs.append(run_metrics)
            print(f"[run_repeated_holdout] converged {len(converged_runs)}/{n_converged} (attempt {attempts})")
        else:
            print(f"[run_repeated_holdout] discarded diverged run (attempt {attempts}), retrying with a new split")

    if len(converged_runs) < n_converged:
        print(f"[run_repeated_holdout] WARNING: only {len(converged_runs)}/{n_converged} converged runs "
              f"after {attempts} attempts")

    return converged_runs
