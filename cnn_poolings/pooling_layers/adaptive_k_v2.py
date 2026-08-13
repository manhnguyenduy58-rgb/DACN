"""
EXPERIMENTAL variant of adaptive-K pooling. Nothing here is imported by the
existing layers, models, callbacks or scripts -- `AdaptiveKFzooling` and every
result produced with it are untouched.

Two changes, motivated by measurements in diagnose_k_gain.py and
diagnose_k_discrimination.py:

(A) The FCM exponent q becomes a learnable per-layer parameter.

    With u_k = d_k^-q / sum_l d_l^-q and d_k = dbar*(1+delta_k), expanding to
    second order gives  log K - H ~ (q*r)^2 / 2,  where r = std_k(d_k)/mean_k(d_k).
    The sensor's gain is the product q*r, not r alone. The paper pins q = 2/(m-1)
    = 2 at m=2, while r was measured at 0.47 / 0.39 / 0.36 across mini-AlexNet's
    three stages -- so the gain is ~0.7-0.9 and the entropy sits at 84-92% of
    log(K_max). Raising q to ~6 (m ~ 1.33) roughly doubles the per-location
    spread of K while leaving the entropy/structure rank correlation intact
    (rho ~ 0.79-0.94 either way), so this widens the sensor rather than merely
    shifting it. Caveat: the quadratic formula is only valid while q*r is small;
    at q=24 it over-predicts the entropy deficit by more than an order of
    magnitude, so it diagnoses the operating point but must not be extrapolated.

(B) The soft mask can be applied per location instead of per layer.

    H_layer averages entropy over ~10^5-10^6 locations, so by the law of large
    numbers it barely moves: the measured batch-to-batch variation of K(t) is
    0.03-0.06 clusters. A layer-level K is therefore a slowly-drifting constant
    by construction and can never react to an individual input. The per-location
    entropy, by contrast, correlates with within-window activation variance at
    rho = 0.77-0.94, and spans K ~ 3.2-8.4 at stage 1 with q=6.

    Section 1.3 of the spec deferred the per-location variant over ragged
    tensors, but that concern does not apply to a soft mask: the mask simply
    grows from shape (K_max,) to (B,H,W,K_max), a dense elementwise tensor that
    vectorises exactly like the memberships. The real cost is that hard gating
    at inference is no longer possible -- every location wants a different K --
    so this variant trades the "static at deploy" speed-up for genuine
    content-adaptive behaviour.

(C) The activations can be normalised before the distance is computed.

    diagnose_k_collapse.py traced the remaining saturation to a third mechanism,
    distinct from both of the obvious guesses. Over 400 training steps the
    relative distance spread r fell by 96% at stage 3 (0.368 -> 0.014) while the
    mean pairwise distance between centers *grew* by 20%. The centers did not
    collapse; the activations walked out from under them. Conv weights and
    BatchNorm rescale the feature distribution every step, and the centers get
    only a weak indirect gradient (through p_map), so they cannot keep up -- the
    data-driven initialisation is exact at step 0 and stale within ~50 steps.

    Standardising each sample's activations per channel over the spatial dims
    before measuring distances puts the memberships in a frame that does not
    move, so r stays meaningful for the whole run. Only the distance computation
    sees the normalised tensor; the Lp pooling of Eq. 8 still operates on the raw
    input, so what gets pooled is unchanged. MorphPooling in this repo uses the
    same contrast normalisation.

Set `mask_mode`, `learnable_q` and `normalize_input` independently to isolate any
single change.

LEGACY MASK BEHAVIOUR AND THE V2 FIX
------------------------------------
Direct measurement on the trained weights (diagnose_pmap.py) shows the pooled
output moves by at most 2% when p_map is replaced by its own spatial mean, and
CV(p_map) is only 0.6-4.2%, across all of mmax / mavg / this layer. The FCM
routing was therefore nearly inert in the original saved comparison.  A later
review also found that the location mask was not permutation-invariant and could
remove the dominant cluster.  The corrected default is ``mask_order='membership'``;
``mask_order='index'`` remains available solely to reproduce the legacy run.

  1. The legacy mask gated clusters by INDEX while ``initialize_centers_v2``
     shuffled the centres.  Lowering K could therefore remove the strongest
     membership.  The corrected mask gates membership RANKS, so rank 0 (the
     strongest cluster at that position) is always retained first.

  2. Memberships must still be renormalised after masking: Eq. 6 is a convex
     average and requires weights that sum to one.  The old ``max(mass, eps)``
     guard broke that invariant when the surviving mass was below eps, allowing
     p_map to approach zero.  The shared parent helper now falls back to the
     original memberships in that numerical edge case.

  3. Location mode cannot be frozen into a single K.  TemperatureAnnealing now
     skips such layers by default; callers can opt in explicitly if a hard
     rank-based truncation is desired for an ablation.

One claim from the same review does NOT hold and was measured out: "dead ReLU
channels drive H to log(K_max) at deep stages". On the trained Mini-AlexNet
weights there are 0.0000% fully-dead spatial positions at every stage; dead
CHANNELS appear only at stage 1 (17/64), and stage 1 is the *least* saturated
stage (H/log K_max = 0.767 vs 0.824 and 0.838 deeper). The mechanism also does
not follow: distances are taken over the whole C-dim vector, so one dead channel
adds a per-cluster constant to d_k instead of equalising the distances.
"""
import numpy as np
import tensorflow as tf

from .adaptive_k_pooling import AdaptiveKFzooling


class AdaptiveKFzoolingV2(AdaptiveKFzooling):
    """
    Adaptive-K pooling with a learnable sensor gain and an optional per-location
    cluster budget.

    Args (beyond the parent's):
        q_init: initial FCM exponent. q = 2/(m-1), so q=2 reproduces the paper's
            m=2.0 and q=6 corresponds to m~1.33.
        learnable_q: if True, q is trained (softplus-parameterised, floored at
            `q_min`); if False it stays at `q_init`.
        q_min: lower bound on q, keeping memberships from collapsing to uniform.
        mask_mode: 'layer' gates clusters with one K(t) per layer (the parent's
            behaviour); 'location' gives every spatial position its own K(t);
            'none' keeps all memberships as a diagnostic fixed-K ablation.
        normalize_input: standardise activations per sample and channel over the
            spatial dims before measuring distances to the centers, so the
            membership frame stops drifting as conv/BN rescale the features. The
            Lp pooling still uses the raw input.
        mask_order: 'membership' applies the location mask to membership ranks
            (permutation-invariant soft top-K). 'index' reproduces the legacy V2
            behaviour that gated fixed cluster indices.
        pool_mode: 'exponent' averages the per-cluster exponents and pools once,
            M_p(x) with p = sum_k u_k p_k -- the original formulation, in which
            the routing only reaches the output through (p_k - pbar). 'mixture'
            pools once per cluster and mixes the results, sum_k u_k M_{p_k}(x),
            making that dependence first order. The two agree exactly when all
            p_k are equal; see _lp_mixture.

    Note on numerics: memberships are computed as softmax(-q*log d) rather than
    d^-q / sum d^-q. The two are algebraically identical, but the direct form
    overflows float32 once q grows -- d^-24 at d=1e-6 is 1e144 -- which is exactly
    the regime a learnable q can wander into.

    Note on the inherited `.m`: the parent stores a fuzzifier, and __init__ sets
    it to 1 + 2/q_init purely so anything introspecting the parent API sees a
    consistent value at construction time. It is NOT kept in sync afterwards --
    V2 computes memberships from `_q()`, never from `.m`, so a learnable q that
    drifts leaves `.m` stale. Read `current_q()` / `current_m()` instead; `.m` is
    also dropped from get_config() for the same reason.
    """

    def __init__(self, k_min=2, k_max=10, pool_size=(2, 2), strides=None, padding='VALID',
                 p_inits=None, p_min=1e-4, p_max=2e1, fzool_type='wavgf',
                 temperature=1.0, mask_offset=0.5, ema_momentum=0.99,
                 q_init=6.0, learnable_q=True, q_min=0.5, mask_mode='location',
                 normalize_input=True, mask_order='membership',
                 pool_mode='exponent', **kwargs):
        if q_init <= 0:
            raise ValueError(f"q_init must be positive, got {q_init}")
        if not 0 < q_min <= q_init:
            raise ValueError(f"need 0 < q_min <= q_init, got q_min={q_min}, q_init={q_init}")
        if mask_mode not in ('layer', 'location', 'none'):
            raise ValueError(
                "mask_mode must be 'layer', 'location' or 'none', "
                f"got {mask_mode}"
            )
        if mask_order not in ('membership', 'index'):
            raise ValueError(
                "mask_order must be 'membership' or 'index', "
                f"got {mask_order}"
            )
        if pool_mode not in ('exponent', 'mixture'):
            raise ValueError(
                "pool_mode must be 'exponent' or 'mixture', "
                f"got {pool_mode}"
            )

        # The parent stores a fuzzifier m; keep it consistent with q for anything
        # that introspects it. q = 2/(m-1)  <=>  m = 1 + 2/q.
        super().__init__(k_min=k_min, k_max=k_max, pool_size=pool_size, strides=strides,
                         padding=padding, p_inits=p_inits, p_min=p_min, p_max=p_max,
                         m=1.0 + 2.0 / q_init, fzool_type=fzool_type,
                         temperature=temperature, mask_offset=mask_offset,
                         ema_momentum=ema_momentum, **kwargs)

        self.q_init = float(q_init)
        self.learnable_q = bool(learnable_q)
        self.q_min = float(q_min)
        self.mask_mode = mask_mode
        self.normalize_input = bool(normalize_input)
        self.mask_order = mask_order
        self.pool_mode = pool_mode

    # ------------------------------------------------------------------ build

    def build(self, input_shape):
        if self.learnable_q:
            # softplus(q_raw) + q_min = q_init  =>  q_raw = log(exp(q_init-q_min)-1)
            offset = max(self.q_init - self.q_min, 1e-3)
            self.q_raw = self.add_weight(
                name='q_raw', shape=(),
                initializer=tf.keras.initializers.Constant(float(np.log(np.expm1(offset)))),
                trainable=True
            )
        super().build(input_shape)

    # ------------------------------------------------------------- components

    def _q(self):
        if self.learnable_q:
            return self.q_min + tf.nn.softplus(self.q_raw)
        return tf.constant(self.q_init, dtype=tf.float32)

    def normalize(self, inputs, eps=1e-6):
        """
        Standardise per sample and channel over the spatial dims.

        Public because the centers must be fitted in the same frame the distances
        are measured in -- see initialize_centers_v2 below.
        """
        if not self.normalize_input:
            return inputs
        mu, var = tf.nn.moments(inputs, axes=[1, 2], keepdims=True)
        return (inputs - mu) / tf.sqrt(var + eps)

    def _memberships_q(self, inputs, centers, num_clusters, eps, q):
        """Eqs. 3-4 with an explicit exponent, evaluated in the log domain."""
        B, H, W, C = (tf.shape(inputs)[0], tf.shape(inputs)[1],
                      tf.shape(inputs)[2], tf.shape(inputs)[3])
        x = tf.reshape(inputs, [B, H * W, C])
        d = tf.norm(tf.expand_dims(x, 2) - tf.reshape(centers, [1, 1, num_clusters, C]),
                    axis=-1) + eps
        d = tf.reshape(d, [B, H, W, num_clusters])
        # softmax(-q log d) == d^-q / sum_l d_l^-q, without the float32 overflow.
        return tf.nn.softmax(-q * tf.math.log(d), axis=-1)

    def _location_mask(self, k_soft, memberships):
        """Return a per-position soft top-K mask.

        The default uses each cluster's membership rank, making the operation
        invariant to a joint permutation of centers and cluster exponents.  The
        non-differentiable ordering is treated as piecewise constant; gradients
        still flow through both ``memberships * mask`` and K(entropy).

        ``mask_order='index'`` reproduces the original V2 implementation for
        comparisons with old weights.
        """
        if self.mask_order == 'membership':
            order = tf.argsort(memberships, axis=-1, direction='DESCENDING',
                               stable=True)
            ranks = tf.argsort(order, axis=-1, stable=True)
            idx = tf.stop_gradient(tf.cast(ranks, k_soft.dtype))
        else:
            idx = tf.range(self.k_max, dtype=k_soft.dtype)
        T = tf.maximum(self.temperature, 1e-3)
        return tf.sigmoid((tf.expand_dims(k_soft, -1) - self.mask_offset - idx) / T)

    # ------------------------------------------------------------------- call

    def call(self, inputs, training=None):
        eps = 1e-6
        q = self._q()
        # Cluster assignment happens in the (optionally normalised) frame; the Lp
        # pooling below still consumes the raw input, so the pooled values keep
        # their original scale and meaning.
        feat = self.normalize(inputs, eps)

        if self.frozen_k is not None:
            # Only reachable in 'layer' mode; freeze_k() rejects 'location'.
            k = self.frozen_k
            u = self._memberships_q(feat, self.centers[:k], k, eps, q)
            p_raw = self.p_raw[:k]
        else:
            p_raw = self.p_raw
            u = self._memberships_q(feat, self.centers, self.k_max, eps, q)
            h_loc = -tf.reduce_sum(u * tf.math.log(u + eps), axis=-1)      # (B,H,W)

            if self.mask_mode == 'layer':
                h_use = self._resolve_h_layer(tf.reduce_mean(h_loc), training)
                mask = tf.reshape(self._soft_mask(self._k_soft(h_use)),
                                  [1, 1, 1, self.k_max])
            elif self.mask_mode == 'location':
                # Every position gets its own budget; no EMA is involved, because
                # reacting to the current input is the entire point here. The EMA
                # is still advanced so monitoring callbacks have something to read.
                self._resolve_h_layer(tf.reduce_mean(h_loc), training)
                mask = self._location_mask(self._k_soft(h_loc), u)         # (B,H,W,K)
            else:
                # Fixed-K diagnostic: preserve the same q, normalization, centers
                # and p_k while removing only the adaptive mask.
                self._resolve_h_layer(tf.reduce_mean(h_loc), training)
                mask = None

            if mask is not None:
                u = self._normalize_masked_memberships(u, mask, eps)

        p_k = self.p_min + tf.sigmoid(p_raw) * (self.p_max - self.p_min)
        u_pooled = tf.nn.avg_pool2d(u, ksize=self.pool_size, strides=self.strides,
                                    padding=self.padding)

        if self.pool_mode == 'mixture':
            return self._lp_mixture(inputs, u_pooled, p_k, eps)

        return self._lp_pool(inputs, self._route_p_map(u_pooled, p_k), eps)

    def _lp_mixture(self, inputs, u_pooled, p_k, eps):
        """
        Membership-weighted mixture of per-cluster Lp pools (``pool_mode='mixture'``).

        The default 'exponent' mode averages the exponents first and pools once,
        out = M_p(x) with p = sum_k u_k p_k.  Because sum_k u_k = 1, perturbing the
        memberships moves that exponent only by sum_k du_k (p_k - pbar): the routing
        reaches the output through the *deviation* of the p_k about their mean, a
        second-order path that vanishes when the p_k sit close together.  Measured
        on the default initialisation (every p_k at 4.0 +- 0.1) it is worth 0.36% of
        the stage-1 output, and the gradient reaching q is ~1e-6.

        Pooling per cluster first and mixing afterwards,

            out = sum_k u_k * M_{p_k}(x),

        makes the dependence first order: d out / d u_k is M_{p_k}(x) itself, which
        differs across k by the full spread of the pooling operators rather than by
        their exponent deviation.  Both forms are convex combinations and agree when
        all p_k are equal, so this is a strict generalisation.  The cost is K power
        means per window instead of one.
        """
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
        window = self.pool_size[0] * self.pool_size[1]
        patches = tf.reshape(patches, (B, out_H, out_W, window, C, 1))

        if self.p_per_channel:
            pc = tf.transpose(p_k)                                  # (C,K)
            p6 = pc[tf.newaxis, tf.newaxis, tf.newaxis, tf.newaxis] # (1,1,1,1,C,K)
            p5 = pc[tf.newaxis, tf.newaxis, tf.newaxis]             # (1,1,1,C,K)
        else:
            p6 = tf.reshape(p_k, (1, 1, 1, 1, 1, -1))
            p5 = tf.reshape(p_k, (1, 1, 1, 1, -1))

        pooled = tf.reduce_mean(tf.pow(tf.abs(patches) + eps, p6), axis=3)
        pooled = tf.pow(pooled + eps, 1.0 / p5)               # (B,H,W,C,K)

        weights = tf.expand_dims(u_pooled, axis=3)            # (B,H,W,1,K)
        return tf.reduce_sum(weights * pooled, axis=-1)       # (B,H,W,C)

    # -------------------------------------------------------- introspection

    def current_q(self):
        """
        The exponent currently in use, as a Python float.

        np.logaddexp(0, x) is softplus(x) evaluated stably, so this agrees with
        `_q()` -- which is what the layer actually computes with -- for every
        value of q_raw. An earlier version clamped q_raw at 30 before applying
        log1p(exp(.)) to dodge overflow, which silently under-reported q once
        q_raw drifted past that clamp: q_raw=50 read back as 30.5, not 50.5.
        """
        if not self.learnable_q:
            return self.q_init
        return float(self.q_min + np.logaddexp(0.0, float(self.q_raw.numpy())))

    def current_m(self):
        """
        The equivalent fuzzifier m = 1 + 2/q, derived from the *current* q.

        Prefer this over the inherited `.m` attribute: `.m` is frozen at
        1 + 2/q_init by __init__ and never updated, so it goes stale as soon as
        a learnable q moves. See the class docstring.
        """
        return 1.0 + 2.0 / self.current_q()

    # -------------------------------------------------------------- freezing

    def freeze_k(self, k=None):
        if self.mask_mode in ('location', 'none'):
            raise ValueError(
                f"freeze_k() is not available with mask_mode='{self.mask_mode}'. "
                "Use mask_mode='layer' when a single static K is required."
            )
        return super().freeze_k(k)

    # --------------------------------------------------------------- config

    def get_config(self):
        config = super().get_config().copy()
        config.pop('m', None)  # m is derived from q here, not stored independently
        config.update({
            'q_init': self.q_init,
            'learnable_q': self.learnable_q,
            'q_min': self.q_min,
            'mask_mode': self.mask_mode,
            'normalize_input': self.normalize_input,
            'mask_order': self.mask_order,
            'pool_mode': self.pool_mode,
        })
        return config


def initialize_centers_v2(model, x, method='quantile', seed=None,
                          max_samples=128, verbose=True):
    """
    Seed every AdaptiveKFzoolingV2 layer's centers from the activations it will
    actually see -- after normalisation, when the layer normalises.

    callbacks.initialize_centers_from_data fits centers to the raw layer input,
    which is the wrong frame once normalize_input is on. Kept here rather than
    patched into callbacks.py so the original adaptive-K path stays untouched.

    Layers are seeded one at a time with the forward pass re-run in between,
    because reseeding a layer changes the activations every deeper layer receives.
    """
    layers = [l for l in model.layers if isinstance(l, AdaptiveKFzoolingV2)]
    if not layers:
        return []
    if method not in ('quantile', 'sample'):
        raise ValueError(f"method must be 'quantile' or 'sample', got {method}")

    rng = np.random.default_rng(seed)
    x = x[:max_samples]
    report = []

    for i, layer in enumerate(layers, 1):
        act = tf.keras.Model(model.inputs, layer.input)(x, training=False)
        act = layer.normalize(act)
        C = int(act.shape[-1])
        flat = tf.reshape(act, [-1, C]).numpy()
        K = layer.k_max

        if method == 'quantile':
            centers = np.stack([np.quantile(flat, qq, axis=0)
                                for qq in np.linspace(0.05, 0.95, K)])
        else:
            centers = flat[rng.choice(len(flat), K, replace=len(flat) < K)]

        # The corrected location mask is rank-based and therefore invariant to
        # center order.  Shuffle only for the explicit legacy index-mask mode.
        if layer.mask_order == 'index':
            centers = centers[rng.permutation(K)]
        centers = centers.astype(np.float32)
        layer.centers.assign(centers)

        d = np.linalg.norm(flat[:, None, :] - centers[None, :, :], axis=-1) + 1e-6
        r = float(np.mean(d.std(-1) / d.mean(-1)))
        report.append(r)
        if verbose:
            print(f"  [center-init-v2] layer {i} ({layer.name}): {method}, "
                  f"normalized={layer.normalize_input}, r={r:.4f}")

    return report
