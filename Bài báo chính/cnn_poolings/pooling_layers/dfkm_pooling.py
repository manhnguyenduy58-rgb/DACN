"""
FCM pooling with DFKM's entropy-regularised memberships (DFKM_POOLING_PLAN.md §7).

`Fzooling` computes memberships from the paper's Eq. 4, which carries a fuzzifier
m that the paper fixed at 2.0 "following common practice" and never swept.  The
mapping m -> q = 2/(m-1) has a pole at m = 1 (dq/dm = -2/(m-1)^2), so m cannot be
learned by gradient descent in that parameterisation, and the sharp end of its
range is exactly where the direct form d^-q overflows float32.

DFKM (Zhang et al., IEEE TFS 2019, DOI 10.1109/TFUZZ.2019.2945232) removes the
fuzzifier.  Its Eq. 8 regularises the clustering objective with the membership
entropy instead, and the closed-form minimiser (Eq. 31) is a softmax over raw
squared distances with a temperature lambda:

    Eq. 8   min_U  sum_ij u_ij d_ij^2 + lambda * sum_ij u_ij log u_ij,  sum_j u_ij = 1
    Eq. 31  u_ij = exp(-d_ij^2 / lambda) / sum_j exp(-d_ij^2 / lambda)

Structurally the two are the same object seen through different lenses:

    paper  u = softmax(-q * log d)      sharpness q = 2/(m-1), pole at m -> 1
    DFKM   u = softmax(-d^2 / lambda)   sharpness 1/lambda, linear, no pole

so lambda is learnable where m is not.  Both are implemented here behind
`membership_mode`; 'fcm' reproduces `Fzooling` bit-for-bit (test 1) so the two can
be compared with nothing else moving.

THE SCALE HAZARD -- read before using scale_norm='none'.  softmax(-q log d) is
scale invariant: multiply every distance by alpha and u is unchanged, because
log alpha is constant across k and softmax subtracts it.  softmax(-d^2/lambda) is
NOT: alpha^2 goes straight into the temperature.  Inside a CNN the activation
scale drifts across layers and across epochs -- the paper's own architecture puts
BatchNorm after every pooling layer partly for that reason -- so a fixed lambda
means the memberships sharpen or blur for reasons that have nothing to do with
the content.  `scale_norm='mean'` divides by the per-location mean distance,
restoring the invariance at the cost of departing from DFKM as published.  It is
the default here, and that deviation must be stated whenever this layer is
reported.  Tests 3-5 pin all three behaviours.

What this layer does NOT fix: the output still leaves through p_map, a convex
combination of the p_k, and ADAPTIVE_V2_REVIEW.md section 8.2 measured accuracy
flat for fixed p in [1, 4].  Better memberships feed a quantity the network was
measured not to be sensitive to.  The endpoints this layer is expected to move
are the ones that do not pass through the exponent: hyper-parameter count,
numerical stability / divergence rate, and -- with aux_loss_weight > 0 -- the
gradient reaching the centers.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer

from .lp_core import normalised_lp_pool, window_validity


class DFKMPooling(Layer):
    def __init__(self, num_clusters=3, pool_size=(2, 2), strides=None, padding='VALID',
                 p_inits=None, p_min=1e-4, p_max=2e1,
                 membership_mode='entropy', m=2.0,
                 lambda_init=None, lambda_learnable=True,
                 lambda_min=1e-3, lambda_max=1e3,
                 scale_norm='mean', aux_loss_weight=0.0,
                 fzool_type='wavgf', output_mode='exponent', routing='learned',
                 affine_per_channel=True, **kwargs):
        super().__init__(**kwargs)
        if membership_mode not in ('fcm', 'entropy'):
            raise ValueError(f"membership_mode must be 'fcm' or 'entropy', "
                             f"got {membership_mode!r}")
        if scale_norm not in ('none', 'mean'):
            raise ValueError(f"scale_norm must be 'none' or 'mean', got {scale_norm!r}")
        if fzool_type.lower() not in ('wavgf', 'maxf'):
            raise ValueError(f"Unknown fzool_type {fzool_type!r}")
        if output_mode not in ('exponent', 'affine', 'spatial'):
            raise ValueError(f"output_mode must be 'exponent', 'affine' or "
                             f"'spatial', got {output_mode!r}")
        if routing not in ('learned', 'random', 'uniform'):
            raise ValueError(f"routing must be 'learned', 'random' or 'uniform', "
                             f"got {routing!r}")

        self.num_clusters = num_clusters
        self.pool_size = tuple(pool_size)
        self.strides = tuple(strides) if strides is not None else tuple(pool_size)
        self.padding = padding.upper()
        self.p_min = p_min
        self.p_max = p_max
        self.p_inits = p_inits
        self.membership_mode = membership_mode
        self.m = m
        self.lambda_init = lambda_init
        self.lambda_learnable = lambda_learnable
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.scale_norm = scale_norm
        self.aux_loss_weight = aux_loss_weight
        self.fzool_type = fzool_type.lower()
        self.output_mode = output_mode
        self.routing = routing
        self.affine_per_channel = affine_per_channel

    # ------------------------------------------------------------------
    # build
    # ------------------------------------------------------------------
    def build(self, input_shape):
        C = input_shape[-1]
        default_p = (self.p_min + self.p_max) / 5.0
        noise = np.random.normal(loc=0.0, scale=0.1, size=self.num_clusters)
        p_init_values = np.clip(default_p + noise, self.p_min, self.p_max) \
            if self.p_inits is None else np.asarray(self.p_inits, dtype=np.float64)

        # Eq. 5 of the paper, same squashing and same inverse-sigmoid init as
        # Fzooling -- test 1 compares the two layers weight for weight.
        frac = np.clip((p_init_values - self.p_min) / (self.p_max - self.p_min),
                       1e-4, 1.0 - 1e-4)
        p_raw_init = np.log(frac / (1.0 - frac))

        # In 'spatial' mode the exponent branch is not evaluated at all, so its
        # weights are left untrainable rather than sitting in the parameter count
        # collecting no gradient -- section 4b matches arms on parameters.
        self.p_raw = self.add_weight(
            name='p_raw', shape=(self.num_clusters,),
            initializer=tf.keras.initializers.Constant(p_raw_init),
            trainable=self.output_mode != 'spatial')
        # routing='random' freezes the partition at initialisation: the control
        # for "does LEARNING the FCM partition contribute anything, or is any
        # fixed partition plus the extra parameters enough?" (PROMPT.md 4b).
        self.centers = self.add_weight(
            name='centers', shape=(self.num_clusters, C),
            initializer='glorot_uniform',
            trainable=self.routing == 'learned')

        if self.output_mode == 'affine':
            # M1: gamma(u) M_p(x) + beta(u).  Starts at gamma=1, beta=0, i.e.
            # exactly the exponent layer, so a difference cannot come from a
            # different starting point.
            shape = (self.num_clusters, C) if self.affine_per_channel \
                else (self.num_clusters, 1)
            self.gamma_k = self.add_weight(name='gamma_k', shape=shape,
                                           initializer='ones', trainable=True)
            self.beta_k = self.add_weight(name='beta_k', shape=shape,
                                          initializer='zeros', trainable=True)
        elif self.output_mode == 'spatial':
            # M2: out = sum_n w(u)_n x_n with w unconstrained in sign.  Starts at
            # 1/|Omega| -- plain average pooling -- and has to earn everything
            # else.  This is the paper's own section 3.4 variant, never evaluated.
            win = self.pool_size[0] * self.pool_size[1]
            self.w_k = self.add_weight(
                name='w_k', shape=(self.num_clusters, win),
                initializer=tf.keras.initializers.Constant(1.0 / win), trainable=True)

        # lambda lives in log space: it has to travel orders of magnitude (raw
        # squared distances in a post-ReLU map span several), and exp() keeps it
        # positive without a constraint hook.  Default 1.0 is the right starting
        # point under scale_norm='mean', where the softmax argument is already
        # O(1) by construction; under 'none' call calibrate_lambda() first.
        lam0 = 1.0 if self.lambda_init is None else float(self.lambda_init)
        self.lambda_raw = self.add_weight(
            name='lambda_raw', shape=(),
            initializer=tf.keras.initializers.Constant(float(np.log(lam0))),
            trainable=self.lambda_learnable)
        super().build(input_shape)

    # ------------------------------------------------------------------
    # membership
    # ------------------------------------------------------------------
    def _lambda(self):
        return tf.clip_by_value(tf.exp(self.lambda_raw), self.lambda_min, self.lambda_max)

    def _distances(self, inputs, eps):
        """(D, d) at every location: squared distance (DFKM) and its root (FCM)."""
        B, H, W, C = (tf.shape(inputs)[0], tf.shape(inputs)[1],
                      tf.shape(inputs)[2], tf.shape(inputs)[3])
        x_reshaped = tf.reshape(inputs, [B, H * W, C])
        x_exp = tf.expand_dims(x_reshaped, 2)
        centers_exp = tf.reshape(self.centers, [1, 1, self.num_clusters, C])
        diff = x_exp - centers_exp
        # eps^2 under the root, as in Fzooling: tf.norm(v) + eps has an infinite
        # derivative at v = 0, so a location sitting exactly on a center would
        # backpropagate inf * 0 = NaN into the centers.  DFKM's squared distance
        # needs no such guard -- d^2 = 0 is a perfectly good softmax argument --
        # but the same tensor serves both modes, so the floor stays.
        sq = tf.reduce_sum(tf.square(diff), axis=-1) + eps * eps
        sq = tf.reshape(sq, [B, H, W, self.num_clusters])
        return sq, tf.sqrt(sq)

    def memberships(self, inputs, eps=1e-6):
        """u at every location, plus the squared distances the aux loss reuses."""
        sq, d = self._distances(inputs, eps)

        if self.routing == 'uniform':
            # Content-independent control: the mechanism keeps every parameter and
            # loses only the dependence on the input (PROMPT.md 4b, row 2).  Checked
            # before the mode branch, so it applies to 'fcm' as well.
            return tf.ones_like(sq) / float(self.num_clusters), sq

        if self.membership_mode == 'fcm':
            # Paper Eq. 4, evaluated as softmax(-q log d): identical value to
            # d^-q / sum_l d_l^-q, but the direct form overflows float32 once q
            # sharpens (2.3e36 at m=1.33, +inf at m=1.25).
            q = 2.0 / (self.m - 1.0)
            return tf.nn.softmax(-q * tf.math.log(d), axis=-1), sq

        lam = tf.cast(self._lambda(), sq.dtype)
        if self.scale_norm == 'mean':
            # Restores the scale invariance DFKM gives up.  Dividing by the mean
            # distance at this location makes the argument dimensionless, so the
            # memberships depend on the SHAPE of the distance profile, not on how
            # large the activations happen to be this epoch.
            denom = lam * (tf.reduce_mean(sq, axis=-1, keepdims=True) + eps)
        else:
            denom = lam
        return tf.nn.softmax(-sq / denom, axis=-1), sq

    def calibrate_lambda(self, x, eps=1e-6):
        """
        Set lambda to the mean squared distance on a real batch.

        Called once before training, not inside `call`: a Keras 3 layer must not
        assign to its own weights during a compiled forward pass, so the plan's
        "calibrate from the first batch" is done explicitly by the runner.  Under
        scale_norm='none' this is what keeps the softmax argument O(1) -- without
        it, lambda = 1 against raw squared distances of order 10-100 saturates the
        memberships to one-hot at initialisation.
        """
        sq, _ = self._distances(tf.convert_to_tensor(x, dtype=self.compute_dtype), eps)
        lam = float(tf.reduce_mean(sq).numpy())
        lam = float(np.clip(lam, self.lambda_min, self.lambda_max))
        self.lambda_raw.assign(np.log(lam))
        return lam

    # ------------------------------------------------------------------
    # call
    # ------------------------------------------------------------------
    def call(self, inputs):
        eps = 1e-6
        u, sq = self.memberships(inputs, eps)

        if self.aux_loss_weight > 0.0:
            # DFKM's J2 (Eq. 14): the clustering objective itself, handed to the
            # optimiser as a term of its own.  Without it the centers are only
            # trained through p_map = sum_k u_k p_k, whose sensitivity is
            # proportional to the SPREAD of the p_k -- measured at 1.1e-4 of
            # gradient norm with the default p_k = 4.0 +- 0.1.  This term reaches
            # the centers whether or not the exponents are spread.
            lam = tf.cast(self._lambda(), sq.dtype)
            aux = tf.reduce_mean(
                tf.reduce_sum(u * sq, axis=-1) / lam
                + tf.reduce_sum(u * tf.math.log(u + eps), axis=-1))
            self.add_loss(self.aux_loss_weight * aux)

        return self.route_output(inputs, u)

    def route_output(self, inputs, u):
        """
        Everything downstream of the memberships, given `u`.

        Split out of `call` so a diagnostic can feed it a UNIFORM u and get the
        genuine "what if the routing said nothing" output -- section 8.3's
        out_delta.  Recomputing that reference by hand in the diagnostic script
        would let the two drift apart, which is how out_delta ends up measuring
        the diagnostic instead of the layer.
        """
        eps = 1e-6
        B = tf.shape(inputs)[0]

        # Window-averaged memberships: one routing vector per output location,
        # shared by every output mode (Eqs. 6/7 are evaluated at this resolution).
        u_pooled = tf.nn.avg_pool2d(u, ksize=self.pool_size, strides=self.strides,
                                    padding=self.padding)

        patches = tf.image.extract_patches(
            images=inputs,
            sizes=[1, self.pool_size[0], self.pool_size[1], 1],
            strides=[1, self.strides[0], self.strides[1], 1],
            rates=[1, 1, 1, 1],
            padding=self.padding)
        out_H, out_W = tf.shape(patches)[1], tf.shape(patches)[2]
        window_size = self.pool_size[0] * self.pool_size[1]
        C = tf.shape(inputs)[-1]
        patches = tf.reshape(patches, (B, out_H, out_W, window_size, C))
        valid = window_validity(inputs, self.pool_size, self.strides, self.padding,
                                window_size)

        if self.output_mode == 'spatial':
            # M2: out_n = sum_n w(u)_n x_n, w free in sign.  No exponent is
            # involved: this is the one output channel that can leave
            # [min(x), max(x)], which every M_p is trapped inside whatever p does.
            w = tf.tensordot(u_pooled, self.w_k, axes=[[3], [0]])      # (B,oH,oW,win)
            if valid is not None:
                w = w * tf.reshape(tf.cast(valid, w.dtype),
                                   (B, out_H, out_W, window_size))
            return tf.reduce_sum(tf.expand_dims(w, -1) * patches, axis=3)

        # Eq. 5: squashed, per-cluster pooling exponents.
        p_k = self.p_min + tf.sigmoid(self.p_raw) * (self.p_max - self.p_min)
        if self.fzool_type == 'wavgf':
            p_map = tf.reduce_sum(u_pooled * tf.reshape(p_k, (1, 1, 1, -1)),
                                  axis=-1, keepdims=True)              # Eq. 6
        else:
            k_star = tf.argmax(u_pooled, axis=-1)                      # Eq. 7
            p_map = tf.gather(p_k, k_star)[..., tf.newaxis]

        # Eq. 8 in the log domain, via the shared helper.  Not reimplemented here:
        # the direct form puts a p-dependent floor of eps^(1/p) on the output
        # (0.5 at p=20), which was a real bug in this repo.
        p_bcast = tf.reshape(p_map, (B, out_H, out_W, 1, 1))
        pooled = normalised_lp_pool(
            tf.math.log(tf.abs(patches) + eps), p_bcast, p_map, window_size, axis=3,
            valid=valid)

        if self.output_mode == 'affine':
            # M1: the memberships control an AMPLITUDE, which lives outside
            # [min(x), max(x)] -- the constraint every exponent choice obeys.
            gamma = tf.tensordot(u_pooled, self.gamma_k, axes=[[3], [0]])
            beta = tf.tensordot(u_pooled, self.beta_k, axes=[[3], [0]])
            return gamma * pooled + beta

        return pooled

    # ------------------------------------------------------------------
    # diagnostics (section 8.3 of the plan)
    # ------------------------------------------------------------------
    def current_lambda(self):
        return float(self._lambda().numpy())

    def membership_entropy(self, x, normalised=True):
        """H(u) at each location, in nats or divided by log K."""
        u, _ = self.memberships(tf.convert_to_tensor(x, dtype=self.compute_dtype))
        h = -tf.reduce_sum(u * tf.math.log(u + 1e-6), axis=-1)
        if normalised:
            h = h / np.log(self.num_clusters)
        return h

    def get_config(self):
        config = super().get_config().copy()
        config.update({
            'num_clusters': self.num_clusters,
            'pool_size': self.pool_size,
            'strides': self.strides,
            'padding': self.padding,
            'p_inits': self.p_inits,
            'p_min': self.p_min,
            'p_max': self.p_max,
            'membership_mode': self.membership_mode,
            'm': self.m,
            'lambda_init': self.lambda_init,
            'lambda_learnable': self.lambda_learnable,
            'lambda_min': self.lambda_min,
            'lambda_max': self.lambda_max,
            'scale_norm': self.scale_norm,
            'aux_loss_weight': self.aux_loss_weight,
            'fzool_type': self.fzool_type,
            'output_mode': self.output_mode,
            'routing': self.routing,
            'affine_per_channel': self.affine_per_channel,
        })
        return config
