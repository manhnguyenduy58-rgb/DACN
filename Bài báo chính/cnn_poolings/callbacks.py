import tensorflow as tf


class PMonitorCallback(tf.keras.callbacks.Callback):
    """
    Logs the per-cluster Lp exponents p_k after every epoch.

    Applies to any layer holding a `p_raw` weight -- the paper's Fzooling family
    (Eq. 6 Mavg / Eq. 7 Mmax) does, since the exponent is what its memberships
    route.
    """

    def __init__(self, verbose=True):
        super().__init__()
        self.verbose = verbose

    def on_epoch_end(self, epoch, logs=None):
        p_values = []
        for i, layer in enumerate(self.model.layers):
            if hasattr(layer, 'p_raw'):
                p_raw = layer.p_raw.numpy()
                p_min = layer.p_min
                p_max = layer.p_max
                p_k = p_min + p_raw * (p_max - p_min)
                p_values.append((i, p_k))

        if self.verbose and p_values:
            msg = " -"
            for i, p_vec in p_values:
                p_str = ", ".join([f"{v:.3f}" for v in p_vec])
                msg += f"  p{i}: [{p_str}]"
            print(msg)
