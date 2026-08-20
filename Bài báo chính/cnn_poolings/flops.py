"""
Parameter and FLOP accounting for an arm (PROMPT.md sections 1a and 4b).

Section 4b refuses to credit FCM routing for a win unless the controls are
matched on parameters AND FLOPs, so both numbers have to appear in every CSV row.
Parameters are exact -- Keras counts them.  FLOPs are an analytic estimate:
convolutions and dense layers are counted exactly (2 * MACs), and the pooling
layers are counted term by term from their own formulas.

Estimate, not measurement, and the reason matters for how it may be used: the
count assumes one multiply-add pair per MAC and ignores memory traffic, kernel
launch overhead and XLA fusion, so it predicts arithmetic work rather than
wall-clock time.  Comparing two arms with it is legitimate -- that is what
"matched FLOPs" means -- but converting it to seconds is not.
"""
import numpy as np
import tensorflow as tf


def _shape(t):
    return [d if d is not None else 1 for d in t.shape]


def _pool_out(layer, in_shape):
    H, W = in_shape[1], in_shape[2]
    ph, pw = layer.pool_size
    sh, sw = layer.strides
    if getattr(layer, 'padding', 'VALID') == 'SAME':
        return int(np.ceil(H / sh)), int(np.ceil(W / sw))
    return (H - ph) // sh + 1, (W - pw) // sw + 1


def layer_flops(layer, in_shape, out_shape):
    """FLOPs for one layer at batch size 1."""
    name = type(layer).__name__

    if name == 'Conv2D':
        k_h, k_w = layer.kernel_size
        c_in = in_shape[-1]
        out_hw = out_shape[1] * out_shape[2]
        flops = 2 * out_hw * layer.filters * k_h * k_w * c_in
        return flops + (out_hw * layer.filters if layer.use_bias else 0)

    if name == 'Dense':
        return 2 * int(np.prod(in_shape[1:])) * layer.units + \
               (layer.units if layer.use_bias else 0)

    if name == 'BatchNormalization':
        return 2 * int(np.prod(in_shape[1:]))

    if name in ('MaxPooling2D', 'AveragePooling2D'):
        return int(np.prod(out_shape[1:])) * (layer.pool_size[0] * layer.pool_size[1])

    if name in ('Fzooling', 'DFKMPooling'):
        H, W, C = in_shape[1], in_shape[2], in_shape[3]
        K = layer.num_clusters
        oh, ow = _pool_out(layer, in_shape)
        win = layer.pool_size[0] * layer.pool_size[1]
        # distances (sub, square, accumulate over C) + softmax + window average of
        # the memberships + the log-domain Lp pool (log, scale, exp per element)
        dist = 3 * H * W * K * C
        soft = 5 * H * W * K
        upool = oh * ow * K * win
        lp = 4 * oh * ow * win * C + 2 * oh * ow * C
        aux = 3 * H * W * K if getattr(layer, 'aux_loss_weight', 0.0) > 0 else 0

        mode = getattr(layer, 'output_mode', 'exponent')
        if mode == 'affine':
            # gamma(u), beta(u): two (K -> C) mixes per output location, then the
            # scale and shift themselves
            lp += 4 * oh * ow * K * C + 2 * oh * ow * C
        elif mode == 'spatial':
            # the exponent branch is not evaluated at all in this mode
            lp = 2 * oh * ow * K * win + 2 * oh * ow * win * C
        return dist + soft + upool + lp + aux

    if name == 'OracleLpPooling2D':
        C = in_shape[3]
        oh, ow = _pool_out(layer, in_shape)
        win = layer.pool_size[0] * layer.pool_size[1]
        route = oh * ow * win * C                        # the avg-pool summary
        if layer.router == 'conv':
            out = C if layer.per_channel else 1
            route += 2 * oh * ow * C * out
        return route + 4 * oh * ow * win * C + 2 * oh * ow * C

    if name in ('LpPooling2D', 'TMaxAvgPooling2D', 'FuzzyPooling2D',
                'FixedFuzzyPooling2D', 'FuzzyPooling2D_FP'):
        oh, ow = _pool_out(layer, in_shape)
        win = layer.pool_size[0] * layer.pool_size[1]
        return 4 * oh * ow * win * in_shape[3]

    return 0        # Flatten, Dropout, Activation, Resizing: no useful arithmetic


def model_cost(model):
    """(n_params, flops) for a built Sequential/Functional model, batch size 1."""
    total = 0
    for layer in model.layers:
        try:
            in_shape, out_shape = _shape(layer.input), _shape(layer.output)
        except (AttributeError, ValueError):
            continue
        total += layer_flops(layer, in_shape, out_shape)
    n_params = int(sum(int(np.prod(w.shape)) for w in model.weights))
    return n_params, int(total)


def trainable_params(model):
    return int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))


def describe(model):
    n_params, flops = model_cost(model)
    return {'n_params': n_params, 'n_params_trainable': trainable_params(model),
            'flops': flops}


if __name__ == '__main__':
    from .models import create_lenet5

    m = create_lenet5(input_shape=(32, 32, 3), num_classes=10, pool_type='avg',
                      batch_norm=True)
    m(tf.zeros((1, 32, 32, 3)))
    print(describe(m))
