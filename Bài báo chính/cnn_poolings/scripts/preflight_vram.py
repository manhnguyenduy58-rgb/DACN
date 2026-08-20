"""
One-batch VRAM pre-flight (PROMPT.md section 4a, plan section 8.2).

The hard constraint is 1.72 GB -- measured, not the card's spec sheet: WSL2 does
not pass the whole GPU through, and TF reports `Created device /device:GPU:0 with
1763 MB memory`.  STL-10 at 96x96 already OOM'd at batch 8 under it.  So any arm
whose memory scales with K * |Omega| * C gets one real forward+backward step at
the target batch size before it is allowed into a sweep.

Reports peak bytes from `tf.config.experimental.get_memory_info`, which is TF's
own allocator peak -- the number that has to fit, not the number nvidia-smi shows
(that includes the CUDA context and any other process).

    python -m cnn_poolings.scripts.preflight_vram --backbone mini_alexnet \
        --arms mavg m1_affine m2_spatial --batch-size 32
"""
import argparse

import numpy as np
import pandas as pd
import tensorflow as tf

from ..flops import describe
from .run_pooling_experiment import build_model, resolve_arm

LIMIT_MB = 1763        # measured on this machine


def one_step(model, x, y, loss_fn):
    opt = tf.keras.optimizers.Adam(learning_rate=1e-4)
    with tf.GradientTape() as tape:
        loss = loss_fn(y, model(x, training=True))
        if model.losses:
            loss = loss + tf.add_n(model.losses)
    grads = tape.gradient(loss, model.trainable_variables)
    opt.apply_gradients(zip(grads, model.trainable_variables))
    return float(loss.numpy())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--backbone', choices=('lenet5', 'mini_alexnet'),
                    default='mini_alexnet')
    ap.add_argument('--arms', nargs='+', default=['mavg', 'm1_affine', 'm2_spatial'])
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--input-shape', type=int, nargs=3, default=[32, 32, 3])
    ap.add_argument('--num-classes', type=int, default=10)
    ap.add_argument('--num-clusters', type=int, default=10)
    ap.add_argument('--m', type=float, default=2.0)
    ap.add_argument('--p-init', choices=('default', 'linspace', 'geomspace'),
                    default='default')
    ap.add_argument('--p-lo', type=float, default=1.0)
    ap.add_argument('--p-hi', type=float, default=4.0)
    args = ap.parse_args()

    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    if not gpus:
        print('  [!] no GPU visible: this measures nothing.  Run it in the WSL '
              'venv with the GPU free.')

    shape = tuple(args.input_shape)
    x = tf.random.uniform((args.batch_size,) + shape)
    y = tf.one_hot(np.random.randint(0, args.num_classes, args.batch_size),
                   args.num_classes)
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.25)

    rows = []
    for spec in args.arms:
        cfg = resolve_arm(spec, args)
        tf.keras.backend.clear_session()
        if gpus:
            tf.config.experimental.reset_memory_stats('GPU:0')
        model = build_model(cfg, args.backbone, shape, args.num_classes)
        model(x[:1], training=False)
        cost = describe(model)
        loss = one_step(model, x, y, loss_fn)
        peak = tf.config.experimental.get_memory_info('GPU:0')['peak'] / 2 ** 20 \
            if gpus else float('nan')
        rows.append({'arm': spec, 'batch': args.batch_size,
                     'peak_MB': round(peak, 1),
                     'headroom_MB': round(LIMIT_MB - peak, 1) if gpus else float('nan'),
                     'fits': bool(peak < LIMIT_MB) if gpus else None,
                     'n_params': cost['n_params'], 'flops': cost['flops'],
                     'step_loss': round(loss, 4)})
        del model

    df = pd.DataFrame(rows)
    print('\n' + df.to_string(index=False))
    print(f'\n  Limit on this machine: {LIMIT_MB} MB (measured).  An arm that does '
          'not fit here does not go into a sweep.')


if __name__ == '__main__':
    main()
