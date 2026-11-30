"""Training-convergence curves for the learning agents (mean and CI across seeds), from outputs/drl/<agent>/seed<k>/episodes.jsonl.

Writes results/convergence.csv (mean and 95% CI over seeds per training episode) and, if
matplotlib is installed, results/convergence.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.metrics import mean_ci

METRICS = ["video_mean_reward", "gaming_mean_reward", "video_violation_rate", "gaming_violation_rate",
           "video_mean_price", "gaming_mean_price", "learn_video_loss", "learn_gaming_loss"]


def convergence(drl_dir: Path, res_dir: Path) -> pd.DataFrame | None:
    rows = []
    for p in sorted(Path(drl_dir).glob("*/seed*/episodes.jsonl")):
        agent, seed = p.parent.parent.name, p.parent.name
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get("training"):
                rows.append({"agent": agent, "seed": seed, **r})
    if not rows:
        print("no training episodes logged yet")
        return None
    df = pd.DataFrame(rows)
    out = []
    for (agent, ep), g in df.groupby(["agent", "episode"]):
        row = {"agent": agent, "episode": ep, "seeds": g["seed"].nunique()}
        for m in METRICS:
            if m in g and g[m].notna().any():
                ci = mean_ci(g[m].dropna())
                row[m], row[m + "_ci95"] = ci["mean"], ci["ci"]
        out.append(row)
    out = pd.DataFrame(out).sort_values(["agent", "episode"])
    out.to_csv(Path(res_dir) / "convergence.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
        for ax, m in zip(axes.ravel(), METRICS[:4]):
            for agent, g in out.groupby("agent"):
                if m in g:
                    ax.plot(g["episode"], g[m], label=agent)
                    ax.fill_between(g["episode"], g[m] - g[m + "_ci95"], g[m] + g[m + "_ci95"], alpha=0.15)
            ax.set_title(m.replace("_", " "))
            ax.set_xlabel("training episode")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(Path(res_dir) / "convergence.png", dpi=150)
    except ImportError:
        pass
    return out
