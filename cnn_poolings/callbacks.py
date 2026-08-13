import numpy as np
import tensorflow as tf

from .pooling_layers import AdaptiveKFzoolingV2


class PMonitorCallback(tf.keras.callbacks.Callback):
    def __init__(self, verbose=True):
        super().__init__()
        self.verbose = verbose

    def on_epoch_end(self, epoch, logs=None):
        p_values = []
        for i, layer in enumerate(self.model.layers):
            if hasattr(layer, 'p_raw'):  # Fzooling 계층은 p_raw를 가짐
                # 정규화된 p 값 계산
                p_raw = layer.p_raw.numpy()
                p_min = layer.p_min
                p_max = layer.p_max
                p_k = p_min + p_raw * (p_max - p_min)
                p_values.append((i, p_k))

        if self.verbose and p_values:
            msg = f" -"
            for i, p_vec in p_values:
                p_str = ", ".join([f"{v:.3f}" for v in p_vec])
                msg += f"  p{i}: [{p_str}]"
            print(msg)


def _adaptive_k_layers(model):
    """Every AdaptiveKFzoolingV2 layer in a model, in forward order."""
    return [l for l in model.layers if isinstance(l, AdaptiveKFzoolingV2)]


class TemperatureAnnealing(tf.keras.callbacks.Callback):
    """
    Curriculum for the soft-mask temperature T of AdaptiveKFzoolingV2 layers.

    Early in training a large T keeps the cluster gate soft, so gradients reach
    K(t) from every cluster and the layer can move its budget freely.  Annealing T
    down makes the gate nearly binary, so the K that gets frozen for deployment
    matches what the network was actually trained with.

    schedule='exponential' (default) follows T(e) = T0 * (T1/T0)^(e/E), which
    spends more epochs in the soft regime than a linear ramp.

    Per-location V2 layers are skipped by default because they cannot be frozen
    into a static K. Set ``include_location=True`` only for an explicit hard-mask
    ablation.
    """

    def __init__(self, t_start=1.0, t_end=0.1, epochs=None, schedule='exponential',
                 verbose=True, include_location=False):
        super().__init__()
        if t_start <= 0 or t_end <= 0:
            raise ValueError("temperatures must be positive")
        if schedule not in ('exponential', 'linear'):
            raise ValueError(f"schedule must be 'exponential' or 'linear', got {schedule}")
        self.t_start = float(t_start)
        self.t_end = float(t_end)
        self.epochs = epochs
        self.schedule = schedule
        self.verbose = verbose
        self.include_location = bool(include_location)

    def on_train_begin(self, logs=None):
        if self.epochs is None:
            self.epochs = self.params.get('epochs', 1) if self.params else 1

    def on_epoch_begin(self, epoch, logs=None):
        total = max(int(self.epochs) - 1, 1)
        frac = min(max(epoch / total, 0.0), 1.0)
        if self.schedule == 'exponential':
            t = self.t_start * (self.t_end / self.t_start) ** frac
        else:
            t = self.t_start + (self.t_end - self.t_start) * frac

        layers = _adaptive_k_layers(self.model)
        # A no-mask diagnostic has no temperature to anneal. A per-location K
        # cannot be frozen, so it is included only for an explicit ablation.
        layers = [layer for layer in layers
                  if getattr(layer, 'mask_mode', 'layer') == 'layer'
                  or (self.include_location
                      and getattr(layer, 'mask_mode', 'layer') == 'location')]
        for layer in layers:
            layer.temperature.assign(t)

        if self.verbose and layers:
            print(f" - temperature: {t:.4f}")


class AdaptiveKMonitor(tf.keras.callbacks.Callback):
    """
    Logs the per-layer entropy and cluster budget after every epoch, and records
    the trajectory in `self.history` for plotting.

    history = {'h_layer': [[per-layer], ...], 'k_soft': [...], 'k_eff': [...]}
    """

    def __init__(self, verbose=True):
        super().__init__()
        self.verbose = verbose
        self.history = {'h_layer': [], 'k_soft': [], 'k_eff': []}

    def on_epoch_end(self, epoch, logs=None):
        layers = _adaptive_k_layers(self.model)
        if not layers:
            return

        h = [l.current_h_layer() for l in layers]
        k_soft = [l.current_k_soft() for l in layers]
        k_eff = [l.current_k_effective() for l in layers]

        self.history['h_layer'].append(h)
        self.history['k_soft'].append(k_soft)
        self.history['k_eff'].append(k_eff)

        if self.verbose:
            parts = [f"L{i}: H={hi:.3f} K={ki:.2f} (eff {ei:.2f})"
                     for i, (hi, ki, ei) in enumerate(zip(h, k_soft, k_eff), 1)]
            print(" - adaptive-K  " + " | ".join(parts))


def initialize_centers_from_data(model, x, method='quantile', seed=None,
                                 max_samples=256, verbose=True):
    """
    Seed every AdaptiveKFzoolingV2 layer's centers from the activations that
    actually reach it, instead of glorot_uniform.

    Why this matters: with fuzzifier m=2 the membership is u_k = d_k^-2/sum_l d_l^-2,
    so it is only peaked when the *relative* spread of the distances,
    r = std_k(d_k)/mean_k(d_k), is appreciable.  glorot_uniform places the centers
    on a shell whose radius has nothing to do with the activation cloud, every d_k
    collapses onto the same value, r -> 0, and the memberships go uniform.  The
    entropy then reads log(K_max) for every input and K(t) pins to K_max -- the
    sensor measures the initialisation, not the image.  See
    cnn_poolings/scripts/diagnose_adaptive_k.py for the measurement.

    method='quantile' spreads the centers over each channel's activation range
    (widest coverage); method='sample' draws real activation vectors.  Either way
    the rows are shuffled, because the soft mask gates clusters off by index --
    an ordered set of centers would make shrinking K systematically drop the
    high-activation clusters rather than the least useful ones.

    Call this once, before fit(), on a representative batch.
    """
    layers = _adaptive_k_layers(model)
    if not layers:
        return []
    if method not in ('quantile', 'sample'):
        raise ValueError(f"method must be 'quantile' or 'sample', got {method}")

    rng = np.random.default_rng(seed)
    x = x[:max_samples]
    report = []

    # One layer at a time, re-running the forward pass each round: re-seeding a
    # layer's centers changes its output, hence the activation distribution every
    # deeper layer receives. Capturing all activations in a single pass would fit
    # layer i+1 to a distribution that no longer exists once layer i is reseeded.
    for i, layer in enumerate(layers, 1):
        probe = tf.keras.Model(inputs=model.inputs, outputs=layer.input)
        act = probe(x, training=False)
        C = int(act.shape[-1])
        flat = tf.reshape(act, [-1, C]).numpy()
        K = layer.k_max

        if method == 'quantile':
            qs = np.linspace(0.05, 0.95, K)
            centers = np.stack([np.quantile(flat, q, axis=0) for q in qs])
        else:
            idx = rng.choice(len(flat), K, replace=len(flat) < K)
            centers = flat[idx]

        centers = centers[rng.permutation(K)].astype(np.float32)
        layer.centers.assign(centers)

        # Relative distance spread: the quantity that decides whether the entropy
        # sensor can discriminate at all.
        d = np.linalg.norm(flat[:, None, :] - centers[None, :, :], axis=-1) + 1e-6
        r = float(np.mean(d.std(axis=-1) / d.mean(axis=-1)))
        report.append(r)
        if verbose:
            print(f"  [center-init] layer {i} ({layer.name}): {method}, "
                  f"|c|={np.linalg.norm(centers, axis=-1).mean():.3f}, "
                  f"|x|={np.linalg.norm(flat, axis=-1).mean():.3f}, r={r:.4f}")

    return report


def freeze_adaptive_k(model, verbose=True):
    """
    Deployment step (c): read each layer's EMA of H_layer, round K(t) to an
    integer, and bake it in.  Returns the list of frozen K values.
    """
    frozen = []
    for i, layer in enumerate(_adaptive_k_layers(model), 1):
        k_soft = layer.current_k_soft()
        k = layer.freeze_k()
        frozen.append(k)
        if verbose:
            print(f"  [freeze] layer {i} ({layer.name}): K(t)={k_soft:.2f} -> K={k}")

    if frozen:
        # Freezing changes Python control flow inside call(), which Keras' cached
        # tf.functions cannot see. Drop them so the next fit/evaluate/predict
        # re-traces against the frozen graph.
        for attr in ('predict_function', 'test_function', 'train_function'):
            if getattr(model, attr, None) is not None:
                setattr(model, attr, None)

    return frozen
