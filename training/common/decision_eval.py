"""Offline orchestration-quality metric (pure numpy).

Applies the deployed slice-selection rule to a model's prediction and scores the
decision against the TRUE next-step demand / RTT: slice price paid, and how often
the chosen slice under-provisions (video) or its latency class is exceeded
(gaming). Every supervised model is scored this way in addition to accuracy, which
shows offline whether better MSE actually gives better decisions.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

import config as C

_VID = np.array([v[0] for v in C.VIDEO_SLICES.values()])
_VID_P = np.array([v[1] for v in C.VIDEO_SLICES.values()])
_GAM_B = np.array([v[0] for v in C.GAMING_SLICES.values()])
_GAM_P = np.array([v[2] for v in C.GAMING_SLICES.values()])


def choose_video(demand_mbps: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(_VID, demand_mbps, side="left")
    return np.minimum(idx, len(_VID) - 1)


def choose_gaming(rtt_ms: np.ndarray, services: np.ndarray) -> np.ndarray:
    """Deployed rule: own class if predicted RTT <= threshold, else the downgrade class."""
    names = list(C.GAMING_SLICES)
    thr = np.array([C.GAMING_RTT_THRESHOLD_MS[s] for s in services])
    own = np.array([names.index(C.GAMING_OWN_CLASS[s]) for s in services])
    down = np.array([names.index(C.GAMING_DOWNGRADE_CLASS[s]) for s in services])
    return np.where(np.asarray(rtt_ms) <= thr, own, down)


def evaluate(pred_mbps, true_mbps, pred_rtt, true_rtt, services) -> Dict[str, float]:
    services = np.asarray(services)
    fam = np.array([C.family(s) for s in services])
    v, g = fam == "video", fam == "gaming"
    out = {}
    if v.any():
        k = choose_video(np.asarray(pred_mbps)[v])
        out["video_price"] = float(_VID_P[k].mean())
        out["video_underprovision_rate"] = float((np.asarray(true_mbps)[v] > _VID[k]).mean())
        out["video_overprovision_mbps"] = float(np.maximum(_VID[k] - np.asarray(true_mbps)[v], 0).mean())
    if g.any():
        svc_g = services[g]
        thr = np.array([C.GAMING_RTT_THRESHOLD_MS[s] for s in svc_g])
        k = choose_gaming(np.asarray(pred_rtt)[g], svc_g)
        own = np.array([list(C.GAMING_SLICES).index(C.GAMING_OWN_CLASS[s]) for s in svc_g])
        choice = svc_g != "RG-TFT"                    # TFT has a single class: no decision to score
        within = np.asarray(true_rtt)[g] <= thr
        out["gaming_price"] = float(_GAM_P[k].mean())
        # premium paid for the strict class although the SLA was lost anyway
        out["gaming_wasted_rate"] = float(((k == own) & ~within & choice).sum() / max(choice.sum(), 1))
        # downgraded although the SLA was achievable (flow left unprotected)
        out["gaming_unprotected_rate"] = float(((k != own) & within & choice).sum() / max(choice.sum(), 1))
    return out
