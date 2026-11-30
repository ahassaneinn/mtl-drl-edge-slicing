"""Loss functions shared by the supervised models.

* custom_qos_loss  : the authors' custom QoS loss, an asymmetric demand loss (used by the
                     MT-EUA backbones). It extends
                     DeepCog's alpha-OMC cost with a new parameter beta that sets the
                     slope of the over-provisioning region.
* pinball_loss     : quantile loss for the novel model and the Stage 2 forecaster.
* slice_decision_loss : the novel decision-focused term. It turns the predicted
                     demand / RTT quantile into a *soft* slice choice over the real
                     catalogue and charges the price of that choice plus an SLA
                     shortfall penalty evaluated with the TRUE next-step demand.
                     Minimising it trains the forecaster on the orchestration cost
                     its predictions cause, not on prediction error alone.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

import config as C


def custom_qos_loss(alpha: float = 10.0, eps: float = 0.01, beta: float = 5.0):
    """Authors' custom QoS loss. x = y_pred - y_true:
      x <= 0                : alpha - eps * x            (under-provisioning, heavy)
      0 < x <= eps * alpha  : alpha - x / eps            (transition)
      x > eps * alpha       : beta * (x - alpha * eps)   (over-provisioning)
    DeepCog's alpha-OMC is the special case beta = 1; beta is our extension.
    Values used: alpha = 10, eps = 0.01, beta = 5."""
    def loss(y_true, y_pred):
        x = tf.reshape(y_pred, [-1]) - tf.reshape(y_true, [-1])
        under = tf.cast(x <= 0.0, tf.float32)
        mid = tf.cast((x > 0.0) & (x <= eps * alpha), tf.float32)
        over = 1.0 - under - mid
        return tf.reduce_mean((alpha - eps * x) * under + (alpha - x / eps) * mid
                              + beta * (x - alpha * eps) * over)
    loss.__name__ = "custom_qos"
    return loss


alpha_omc_loss = custom_qos_loss     # backwards-compatible alias


def pinball_loss(quantiles=C.QUANTILES):
    q = tf.constant(quantiles, tf.float32)[None, :]

    def loss(y_true, y_pred):                  # y_pred: (B, Q), y_true: (B,) or (B,1)
        y = tf.reshape(y_true, [-1, 1])
        e = y - y_pred
        return tf.reduce_mean(tf.maximum(q * e, (q - 1.0) * e))
    loss.__name__ = "pinball"
    return loss


# ---------------------------------------------------------------------------
# Decision-focused slice loss (novel)
# ---------------------------------------------------------------------------
_VID = np.array([v[0] for v in C.VIDEO_SLICES.values()], np.float32)        # Mbps
_VID_P = np.array([v[1] for v in C.VIDEO_SLICES.values()], np.float32)
_VIDEO_IDX = [C.SERVICES.index(s) for s in C.VIDEO_SERVICES]
# per service index: SLA threshold, own-class price, downgrade-class price (0 for video rows)
_THR = np.array([C.GAMING_RTT_THRESHOLD_MS.get(s, 1.0) for s in C.SERVICES], np.float32)
_P_OWN = np.array([C.GAMING_SLICES[C.GAMING_OWN_CLASS[s]][2] if s in C.GAMING_OWN_CLASS else 0.0
                   for s in C.SERVICES], np.float32)
_P_DOWN = np.array([C.GAMING_SLICES[C.GAMING_DOWNGRADE_CLASS[s]][2] if s in C.GAMING_OWN_CLASS else 0.0
                    for s in C.SERVICES], np.float32)


def _soft_choice(score):            # lower score = better
    return tf.nn.softmax(-score, axis=-1)


def slice_decision_loss(len_mean: float, len_std: float, rtt_mean: float, rtt_std: float,
                        q_index: int = 2, temperature: float = 0.05,
                        under_weight: float = 4.0, shortfall_scale: float = 1.0):
    """Expected (price + SLA shortfall) of the slice a forecaster's quantile would pick.

    Inputs to the returned function:
      y_true  : (B, 3)  = [true scaled LengthLog, true scaled ARTT, service index]
      y_pred  : (B, 2Q) = [demand quantiles (scaled log), RTT quantiles (scaled)]
    The catalogue rule mirrors the deployed one: video picks the cheapest slice whose
    capacity covers the provisioning quantile (softmax relaxation); gaming keeps the
    game's own latency class when the RTT quantile is within the SLA threshold and
    otherwise downgrades (sigmoid relaxation). Gaming errors are charged as: premium
    wasted on the strict class when the true RTT misses the SLA anyway, or an
    unprotected-flow penalty when the flow was downgraded although the SLA was
    achievable.
    """
    vid_cap = tf.constant(_VID)[None, :]
    vid_p = tf.constant(_VID_P)[None, :]
    thr_t, p_own_t, p_down_t = tf.constant(_THR), tf.constant(_P_OWN), tf.constant(_P_DOWN)
    nq = len(C.QUANTILES)
    video_ids = tf.constant(_VIDEO_IDX, tf.int64)

    def to_mbps(scaled_log):
        return tf.math.expm1(scaled_log * len_std + len_mean) * 8.0 / 1e6

    def loss(y_true, y_pred):
        true_len, true_rtt = y_true[:, 0], y_true[:, 1]
        svc = tf.cast(y_true[:, 2], tf.int64)
        is_video = tf.cast(tf.reduce_any(tf.equal(svc[:, None], video_ids[None, :]), axis=1),
                           tf.float32)
        d_hat = to_mbps(y_pred[:, q_index])[:, None]          # provisioning quantile
        d_true = to_mbps(true_len)[:, None]
        r_hat = y_pred[:, nq + q_index] * rtt_std + rtt_mean
        r_true = true_rtt * rtt_std + rtt_mean

        # video: penalise picking a slice smaller than the predicted need
        v_score = (vid_p + under_weight * tf.nn.relu(d_hat - vid_cap) / vid_cap) / temperature
        v_w = _soft_choice(v_score)
        v_cost = vid_p + under_weight * tf.nn.relu(d_true - vid_cap) / vid_cap * shortfall_scale
        video_loss = tf.reduce_sum(v_w * v_cost, axis=1)

        # gaming: keep own class iff predicted RTT within the threshold (soft)
        thr = tf.gather(thr_t, svc)
        p_own, p_down = tf.gather(p_own_t, svc), tf.gather(p_down_t, svc)
        w_own = tf.sigmoid((thr - r_hat) / (temperature * thr))
        within = tf.sigmoid((thr - r_true) / (0.02 * thr))          # smooth 1{true RTT <= thr}
        has_choice = tf.cast(tf.not_equal(p_own, p_down), tf.float32)   # RG-TFT has one class
        gaming_loss = (w_own * p_own + (1.0 - w_own)
                       * (p_down + has_choice * under_weight * within * shortfall_scale * p_own))

        return tf.reduce_mean(is_video * video_loss + (1.0 - is_video) * gaming_loss)
    loss.__name__ = "slice_decision"
    return loss
