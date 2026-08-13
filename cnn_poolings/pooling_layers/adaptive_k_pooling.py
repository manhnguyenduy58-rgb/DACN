"""
Adaptive-K fuzzy pooling (PART 1 -- ADAPTIVE K).

Addresses the "moderate sensitivity to hyperparameters such as the number of
clusters K" limitation of the base Mavg/Mmax layer (`Fzooling`), where the paper
fixes K = num_classes and shares that single K across every pooling stage.

Core idea: the FCM memberships u_{b,ij,k} of Eq. 4 already encode how ambiguous a
location is.  Their Shannon entropy

    H(u_{b,ij}) = - sum_k u_{b,ij,k} log(u_{b,ij,k} + eps)        in [0, log K_max]

is therefore a free "difficulty sensor": H ~ 0 means the location falls cleanly
into one cluster (flat background -> few clusters needed), H ~ log K_max means the
location is maximally ambiguous (object boundary / texture -> many clusters
needed).  Averaging H over the layer gives a per-layer cluster budget

    K(t) = K_min + (K_max - K_min) * H_layer / log(K_max)

Two implementation details matter more than the formula itself:

1.  `round()` has no gradient, and hard-slicing `u[..., :K]` would both block the
    gradient to K and make the loss jump whenever K crosses an integer.  Instead a
    *soft mask* switches cluster k off smoothly:

        mask_k = sigmoid((K(t) - offset - k) / T),  k = 0 .. K_max-1
        u <- normalize(u * mask)

    so the gradient flows into K(t) -> H_layer -> memberships -> centers.
    Annealing T from ~1.0 down to ~0.1 during training turns the soft gate into a
    near-binary one (see `TemperatureAnnealing` in cnn_poolings/callbacks.py).

2.  K(t) is a *batch* statistic while training, exactly like BatchNorm's moments,
    so an EMA of H_layer is tracked and used at inference.  That keeps inference
    deterministic and lets `freeze_k()` bake a single integer K per layer into the
    deployed model -- "adaptive while training, static while deploying" -- which
    is where the O(N*C*K) saving is actually realised.

Everything downstream of the masked memberships (Eqs. 5-8) is identical to
`Fzooling`, so the two layers are directly comparable.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer


class AdaptiveKFzooling(Layer):
    """
    FCM-driven soft pooling with an entropy-adaptive number of clusters.

    Args:
        k_min: lower bound of the cluster budget (paper's K is replaced by this range).
        k_max: upper bound; this many centers are always allocated (see note below).
        pool_size / strides / padding: as in `Fzooling`.
        p_inits, p_min, p_max: per-cluster Lp exponent parameterisation (Eq. 5).
        m: FCM fuzzifier (Eq. 4), 2.0 in the paper.
        fzool_type: 'wavgf' -> Membership Averaging (Eq. 6), 'maxf' -> Membership
            Maxing (Eq. 7).
        temperature: initial soft-mask temperature T.  Stored as a non-trainable
            weight so a callback can anneal it.
        mask_offset: shifts the sigmoid cut point.  With the default 0.5 the mask
            satisfies sum_k mask_k ~= K(t), i.e. K(t)=2 really switches on 2
            clusters.  Set to 0.0 to reproduce the un-centred sketch formula
            sigmoid((K - k)/T), which leaves ~0.5 extra cluster on.
        ema_momentum: momentum of the inference-time EMA of H_layer.

    Note on memory: K_max centers are always allocated, so the *parameter* count
    does not shrink -- only the compute does, and only once K is frozen (or
    hard-gated) at inference.  Shrinking the parameter count as well requires
    pruning the unused centers after training.
    """

    def __init__(self, k_min=2, k_max=10, pool_size=(2, 2), strides=None, padding='VALID',
                 p_inits=None, p_min=1e-4, p_max=2e1, m=2.0, fzool_type='wavgf',
                 temperature=0.5, mask_offset=0.5, ema_momentum=0.99,
                 p_per_channel=False, **kwargs):
        super(AdaptiveKFzooling, self).__init__(**kwargs)

        if k_max < 2:
            raise ValueError(f"k_max must be >= 2 (log(k_max) normaliser), got {k_max}")
        if not 1 <= k_min <= k_max:
            raise ValueError(f"need 1 <= k_min <= k_max, got k_min={k_min}, k_max={k_max}")

        self.k_min = int(k_min)
        self.k_max = int(k_max)
        self.pool_size = tuple(pool_size)
        self.strides = tuple(strides) if strides is not None else tuple(pool_size)
        self.padding = padding.upper()
        self.p_min = p_min
        self.p_max = p_max
        self.p_inits = p_inits
        self.m = m
        self.fzool_type = fzool_type.lower()
        self.temperature_init = temperature
        self.mask_offset = float(mask_offset)
        self.ema_momentum = float(ema_momentum)
        self.p_per_channel = bool(p_per_channel)

        if self.fzool_type not in ('wavgf', 'maxf'):
            raise ValueError(f"fzool_type must be 'wavgf' or 'maxf', got {fzool_type}")

        # Set by freeze_k(): a Python int, so slicing happens at trace time and the
        # frozen graph really does less work.
        self.frozen_k = None

    # ------------------------------------------------------------------ build

    def build(self, input_shape):
        C = input_shape[-1]

        # Eq. 5 initialisation, identical to Fzooling but over K_max clusters.
        default_p = (self.p_min + self.p_max) / 5.0
        noise = np.random.normal(loc=0.0, scale=0.1, size=self.k_max)
        p_init_values = (np.clip(default_p + noise, self.p_min, self.p_max)
                         if self.p_inits is None else np.asarray(self.p_inits))
        frac = np.clip((p_init_values - self.p_min) / (self.p_max - self.p_min), 1e-4, 1.0 - 1e-4)
        p_raw_init = np.log(frac / (1.0 - frac))

        # One exponent per cluster (K,), or one per cluster and channel (K, C).
        # The scalar form makes p_map a single number per pooling window, shared
        # by every channel; measured on LeNet-5/CIFAR-10 the accuracy is flat in
        # that number across p in [1, 4], so a router whose only output is that
        # scalar has very little to gain. The per-channel form lets different
        # feature maps be pooled differently at the same location.
        p_shape = (self.k_max, C) if self.p_per_channel else (self.k_max,)
        if self.p_per_channel:
            p_raw_init = np.repeat(np.asarray(p_raw_init)[:, None], C, axis=1)

        self.p_raw = self.add_weight(
            name='p_raw', shape=p_shape,
            initializer=tf.keras.initializers.Constant(p_raw_init), trainable=True
        )
        self.centers = self.add_weight(
            name='centers', shape=(self.k_max, C),
            initializer='glorot_uniform', trainable=True
        )

        # Non-trainable state -------------------------------------------------
        # Soft-mask temperature; a callback anneals this 1.0 -> 0.1.
        self.temperature = self.add_weight(
            name='temperature', shape=(),
            initializer=tf.keras.initializers.Constant(self.temperature_init),
            trainable=False
        )
        # Running mean of H_layer, used at inference (BatchNorm-style).
        self.h_ema = self.add_weight(
            name='h_ema', shape=(),
            initializer=tf.keras.initializers.Zeros(), trainable=False
        )
        # 0 until the first training step has populated h_ema.
        self.ema_init = self.add_weight(
            name='ema_init', shape=(),
            initializer=tf.keras.initializers.Zeros(), trainable=False
        )

        super().build(input_shape)

    # ------------------------------------------------------------- call parts

    def _memberships(self, inputs, centers, num_clusters, eps):
        """Eqs. 3-4: FCM memberships of every location w.r.t. `centers`."""
        B, H, W, C = tf.shape(inputs)[0], tf.shape(inputs)[1], tf.shape(inputs)[2], tf.shape(inputs)[3]

        x_reshaped = tf.reshape(inputs, [B, H * W, C])
        x_exp = tf.expand_dims(x_reshaped, 2)
        centers_exp = tf.reshape(centers, [1, 1, num_clusters, C])
        dists = tf.norm(x_exp - centers_exp, axis=-1) + eps
        dists = tf.reshape(dists, [B, H, W, num_clusters])

        # u_k = d_k^-q / sum_l d_l^-q with q = 2/(m-1); avoids the (B,H,W,K,K)
        # ratio tensor of the textbook form. Written as softmax(-q log d): same
        # value, but the direct d^-q overflows float32 once the fuzzifier sharpens
        # (see the note in fzooling.py). Harmless at the default m=2.0, and this
        # keeps the layer usable if m is ever lowered.
        q = 2.0 / (self.m - 1.0)
        return tf.nn.softmax(-q * tf.math.log(dists), axis=-1)

    def _resolve_h_layer(self, h_batch, training):
        """
        Return the H_layer actually used this call, and update the EMA.

        Training  -> use the current batch statistic (and fold it into the EMA).
        Inference -> use the EMA, falling back to the batch value if the layer has
                     never seen a training step (so an untrained layer still works).
        """
        if training is None:
            training = False

        if tf.is_tensor(training):
            train_f = tf.cast(training, tf.float32)
            do_assign = True
        else:
            train_f = tf.constant(1.0 if training else 0.0, dtype=tf.float32)
            do_assign = bool(training)

        # Read the state once, up front: everything below is computed from these
        # snapshots so the result never depends on assign ordering.
        h_prev = tf.convert_to_tensor(self.h_ema)
        init_prev = tf.convert_to_tensor(self.ema_init)
        populated = init_prev > 0.5

        blended = tf.where(populated,
                           self.ema_momentum * h_prev + (1.0 - self.ema_momentum) * h_batch,
                           h_batch)
        h_infer = tf.where(populated, h_prev, h_batch)
        h_use = train_f * h_batch + (1.0 - train_f) * h_infer

        if do_assign:
            # No-ops when train_f == 0, so a tensor `training` stays correct.
            self.h_ema.assign(train_f * blended + (1.0 - train_f) * h_prev)
            self.ema_init.assign(tf.maximum(init_prev, train_f))

        return h_use

    def _k_soft(self, h_layer):
        """K(t) = K_min + (K_max - K_min) * H_layer / log(K_max), clipped to range."""
        span = float(self.k_max - self.k_min)
        k = self.k_min + span * h_layer / tf.math.log(float(self.k_max))
        return tf.clip_by_value(k, float(self.k_min), float(self.k_max))

    def _soft_mask(self, k_soft):
        """
        mask_k = sigmoid((K(t) - offset - k) / T) for k = 0..K_max-1.

        Monotonically decreasing in k, differentiable in K(t), and with the default
        offset=0.5 it satisfies sum_k mask_k ~= K(t).
        """
        idx = tf.range(self.k_max, dtype=tf.float32)
        T = tf.maximum(self.temperature, 1e-3)
        return tf.sigmoid((k_soft - self.mask_offset - idx) / T)

    def _normalize_masked_memberships(self, memberships, mask, eps):
        """Apply ``mask`` while preserving a valid membership distribution.

        Dividing by ``max(mass, eps)`` is not a safe guard here.  If the mask
        removes the dominant cluster, the surviving mass can be positive but
        smaller than ``eps``; the resulting memberships then sum to much less
        than one.  For Mavg that can push ``p_map`` close to zero and make the
        final ``1 / p_map`` power overflow.

        Use an exact normalisation whenever the mass is numerically meaningful,
        and fall back to the original (already normalised) memberships when it
        is not.  The fallback also avoids gradients proportional to ``1/mass``
        in the underflow regime.
        """
        masked = memberships * mask
        mass = tf.reduce_sum(masked, axis=-1, keepdims=True)
        has_mass = mass > tf.cast(eps, mass.dtype)
        safe_mass = tf.where(has_mass, mass, tf.ones_like(mass))
        normalized = masked / safe_mass
        return tf.where(has_mass, normalized, memberships)

    def _route_p_map(self, u_pooled, p_k):
        """
        Eqs. 6/7 at output resolution: the exponent each pooling window uses.

        Shape is (B,H,W,1) in the default scalar mode and (B,H,W,C) when
        ``p_per_channel`` is on; _lp_pool broadcasts either.
        """
        if self.fzool_type == 'wavgf':
            if self.p_per_channel:
                return tf.einsum('bhwk,kc->bhwc', u_pooled, p_k)
            return tf.reduce_sum(u_pooled * tf.reshape(p_k, (1, 1, 1, -1)),
                                 axis=-1, keepdims=True)
        gathered = tf.gather(p_k, tf.argmax(u_pooled, axis=-1))
        return gathered if self.p_per_channel else gathered[..., tf.newaxis]

    def _lp_pool(self, inputs, p_map, eps):
        """Eq. 8: normalised Lp pooling, one exponent per output window."""
        B = tf.shape(inputs)[0]
        C = tf.shape(inputs)[3]

        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, self.pool_size[0], self.pool_size[1], 1],
            strides=[1, self.strides[0], self.strides[1], 1],
            rates=[1, 1, 1, 1],
            padding=self.padding
        )
        out_H = tf.shape(patches)[1]
        out_W = tf.shape(patches)[2]
        window_size = self.pool_size[0] * self.pool_size[1]
        patches = tf.reshape(patches, (B, out_H, out_W, window_size, C))

        # (B,H,W,1) broadcasts over the channel axis; (B,H,W,C) selects per channel.
        p_bcast = tf.expand_dims(p_map, axis=3)
        x_pow = tf.pow(tf.abs(patches) + eps, p_bcast)
        pooled = tf.reduce_mean(x_pow, axis=3)
        return tf.pow(pooled + eps, 1.0 / p_map)

    # ------------------------------------------------------------------- call

    def call(self, inputs, training=None):
        eps = 1e-6

        if self.frozen_k is not None:
            # Deployment path: K is a Python int, so the centers/exponents are
            # sliced at trace time and the O(N*C*K) work really shrinks.
            k = self.frozen_k
            centers, p_raw = self.centers[:k], self.p_raw[:k]
            u = self._memberships(inputs, centers, k, eps)
            num_clusters = k
        else:
            num_clusters = self.k_max
            centers, p_raw = self.centers, self.p_raw
            u = self._memberships(inputs, centers, num_clusters, eps)

            # Entropy of the memberships -> per-layer cluster budget.
            h_loc = -tf.reduce_sum(u * tf.math.log(u + eps), axis=-1)   # (B,H,W)
            h_layer = tf.reduce_mean(h_loc)
            h_layer = self._resolve_h_layer(h_layer, training)

            # Soft gate instead of a hard slice, so the gradient reaches K(t).
            mask = self._soft_mask(self._k_soft(h_layer))               # (K_max,)
            mask = tf.reshape(mask, [1, 1, 1, self.k_max])
            u = self._normalize_masked_memberships(u, mask, eps)

        # Eq. 5: squashed per-cluster exponents.
        p_k = self.p_min + tf.sigmoid(p_raw) * (self.p_max - self.p_min)

        # Eqs. 6/7 are evaluated at output resolution: one exponent per window.
        u_pooled = tf.nn.avg_pool2d(u, ksize=self.pool_size, strides=self.strides,
                                    padding=self.padding)

        return self._lp_pool(inputs, self._route_p_map(u_pooled, p_k), eps)

    # -------------------------------------------------------- introspection

    def current_h_layer(self):
        """EMA of H_layer as a Python float (0.0 before the first training step)."""
        return float(self.h_ema.numpy())

    def current_k_soft(self):
        """Continuous cluster budget K(t) implied by the current EMA."""
        h = self.current_h_layer()
        span = float(self.k_max - self.k_min)
        k = self.k_min + span * h / np.log(float(self.k_max))
        return float(np.clip(k, self.k_min, self.k_max))

    def current_mask(self):
        """The soft mask as a numpy array of shape (k_max,)."""
        k_soft = self.current_k_soft()
        idx = np.arange(self.k_max, dtype=np.float64)
        T = max(float(self.temperature.numpy()), 1e-3)
        return 1.0 / (1.0 + np.exp(-(k_soft - self.mask_offset - idx) / T))

    def current_k_effective(self):
        """sum_k mask_k -- how many clusters are actually switched on."""
        return float(self.current_mask().sum())

    # -------------------------------------------------------------- freezing

    def freeze_k(self, k=None):
        """
        Bake a single integer K into the layer for deployment.

        With no argument K is rounded from the EMA-derived K(t).  After freezing,
        only the first K centers are used and the soft mask is bypassed entirely.
        Returns the K that was set.

        Note: this changes the Python control flow inside `call`, so any already
        traced `tf.function` (e.g. a cached `model.predict` graph) must be
        re-traced.  Direct eager calls -- `model(x, training=False)` -- pick the
        change up immediately.
        """
        if k is None:
            k = int(np.clip(round(self.current_k_soft()), self.k_min, self.k_max))
        k = int(k)
        if not self.k_min <= k <= self.k_max:
            raise ValueError(f"k must lie in [{self.k_min}, {self.k_max}], got {k}")
        self.frozen_k = k
        return k

    def unfreeze_k(self):
        """Return the layer to the adaptive (soft-mask) regime."""
        self.frozen_k = None

    # --------------------------------------------------------------- config

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'k_min': self.k_min,
            'k_max': self.k_max,
            'pool_size': self.pool_size,
            'strides': self.strides,
            'padding': self.padding,
            'p_inits': self.p_inits,
            'p_min': self.p_min,
            'p_max': self.p_max,
            'm': self.m,
            'fzool_type': self.fzool_type,
            'temperature': self.temperature_init,
            'mask_offset': self.mask_offset,
            'ema_momentum': self.ema_momentum,
            'p_per_channel': self.p_per_channel,
        })
        return config
