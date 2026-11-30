"""ONE evaluation script for every method (baseline, Stage 1, heuristics, SOTA agents, proposed
agents), computed from the ns-3 per-flow logs, separately for every evaluation scenario.

Layout: outputs/ns3/<scenario>/<method>/seed<k>/flow_metrics.csv  (written by orchestrator.cc)

Per scenario it writes:
  ns3_summary_<scenario>.csv          mean and 95% CI over seeds, per pricing scenario
  ns3_summary_<scenario>_per_run.csv  one row per (method, seed, pricing scenario)
and, for the baseline (same servers as the trace):
  validation_<scenario>.csv           simulated vs measured (trace) RTT per service

Rules:
  * every method of a scenario must replay the SAME rows (refuses otherwise);
  * RTT and throughput are reported as means;
  * slicing cost, SLA penalty and violation rate use one definition (config.py), reported in
    total, per flow and per delivered GB;
  * resource-based metrics: reserved Mbps x holding time,
    delivered/reserved efficiency, and a time-weighted slice cost (price per slice-second);
  * decision latency (agent round trip measured by ns-3) for the runtime/complexity analysis;
  * (2026-11-29) video SLA = no failure AND RTT <= 150 ms AND throughput >= 90% of demand, the same
    definition the agents are trained with; unmet bandwidth is charged in the total cost
    (SHORTFALL_PRICE_FACTOR x the price of reserving it). Before, a method that reserved the
    1 Mbps slice for everything looked cheapest because starving video cost nothing;
  * savings_pct is measured against config.COST_REFERENCE ('static': recorded server + largest
    slice). 'baseline' (recorded server + slice rule on the TRUE demand/RTT) is an oracle.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

import config as C
from common.metrics import mean_ci

PRICE = {**{k: v[1] for k, v in C.VIDEO_SLICES.items()}, **{k: v[2] for k, v in C.GAMING_SLICES.items()}}
SCENARIOS = {"balanced": (1.0, 1.0), "resource_constrained": (1.5, 0.5), "sla_critical": (0.5, 3.0)}


def threshold(service: str) -> float:
    return C.GAMING_RTT_THRESHOLD_MS.get(service, C.VIDEO_RTT_THRESHOLD_MS)


def flow_summary(df: pd.DataFrame, price_scale=1.0, eta_scale=1.0) -> Dict[str, float]:
    df = df.copy()
    df["family"] = df["service"].map(C.family)
    ok = df["failed"] == 0
    tau = df["service"].map(threshold)
    viol_ms = np.where(ok, np.maximum(df["rtt_ms"] - tau, 0.0), 0.0)
    latency_penalty = C.SLA_PENALTY_ETA * eta_scale * float((viol_ms ** 2).sum())
    # unmet video bandwidth (also for failed flows: what they did not get was not delivered)
    is_video = df["family"] == "video"
    req = (df["demand_bytes"] * 8 / 1e6).clip(upper=40.0)
    shortfall = np.where(is_video, np.maximum(C.VIDEO_THR_TOLERANCE * req - df["throughput_mbps"].fillna(0), 0), 0)
    shortfall_penalty = C.SHORTFALL_PRICE_FACTOR * C.VIDEO_PRICE_PER_MBPS * eta_scale * float(shortfall.sum())
    penalty = latency_penalty + shortfall_penalty
    price = df["slice"].map(PRICE)
    slicing = price_scale * float(price.sum())
    gb = df.loc[ok, "rx_bytes"].sum() / 1e9
    hold = df["duration_s"].clip(lower=1.0)                       # a slice is held for >= 1 s
    reserved_mbps_s = float((df["reserved_mbps"] * hold).sum()) if "reserved_mbps" in df else np.nan
    out = {"flows": len(df), "failed_rate": float((~ok).mean()), "slicing_cost": slicing,
           "latency_penalty": latency_penalty, "shortfall_penalty": shortfall_penalty,
           "sla_penalty": penalty, "total_cost": slicing + penalty,
           "cost_per_flow": (slicing + penalty) / len(df), "cost_per_gb": (slicing + penalty) / max(gb, 1e-9),
           "time_weighted_cost": price_scale * float((price * hold).sum()),
           "reserved_mbps_s": reserved_mbps_s,
           "reservation_efficiency": float(df["rx_bytes"].sum() * 8 / 1e6 / reserved_mbps_s)
           if reserved_mbps_s and reserved_mbps_s > 0 else np.nan}
    if "decision_ms" in df:
        out["decision_ms_mean"] = float(df["decision_ms"].mean())
        out["decision_ms_p95"] = float(df["decision_ms"].quantile(0.95))
    for fam in ("video", "gaming"):
        f = df["family"] == fam
        m = f & ok
        if not f.any():
            continue
        out[f"{fam}_flows"] = int(f.sum())
        out[f"{fam}_failed_rate"] = float((~ok[f]).mean())
        out[f"{fam}_price_mean"] = float(price[f].mean())
        if m.any():
            out[f"{fam}_thr_mean"] = float(df.loc[m, "throughput_mbps"].mean())
            out[f"{fam}_rtt_mean"] = float(df.loc[m, "rtt_ms"].mean())
            out[f"{fam}_rtt_p95"] = float(df.loc[m, "rtt_ms"].quantile(0.95))
        rtt_bad = (df.loc[f, "rtt_ms"] > tau[f]) | ~ok[f]
        if fam == "video":
            under = df.loc[f, "throughput_mbps"].fillna(0) < C.VIDEO_THR_TOLERANCE * req[f]
            out["video_underprovision_rate"] = float(under.mean())
            out["video_rtt_violation_rate"] = float(rtt_bad.mean())          # the old RTT-only definition
            out["video_violation_rate"] = float((rtt_bad | under).mean())    # = drl/common.py::sla_violated
        else:
            out[f"{fam}_violation_rate"] = float(rtt_bad.mean())
    return out


def validation(df: pd.DataFrame) -> pd.DataFrame:
    """Simulated RTT vs the RTT measured in the real 5G network (trace ARTT), per service."""
    rows = []
    ok = df[df["failed"] == 0]
    for svc, g in ok.groupby("service"):
        e = g["rtt_ms"] - g["trace_artt"]
        rows.append({"service": svc, "flows": len(g), "sim_rtt_median": g["rtt_ms"].median(),
                     "trace_rtt_median": g["trace_artt"].median(), "sim_rtt_p95": g["rtt_ms"].quantile(0.95),
                     "trace_rtt_p95": g["trace_artt"].quantile(0.95), "mae_ms": e.abs().mean(),
                     "bias_ms": e.mean(), "pearson_r": g["rtt_ms"].corr(g["trace_artt"])})
    return pd.DataFrame(rows)


def evaluate(scen_dir: Path, out_csv: Path, baseline: str = "baseline",
             reference: str = C.COST_REFERENCE) -> pd.DataFrame:
    runs = sorted(scen_dir.glob("*/seed*/flow_metrics.csv"))
    if not runs:
        raise SystemExit(f"No flow_metrics.csv under {scen_dir}")
    ref_rows, rows = None, []
    for p in runs:
        method, seed = p.parent.parent.name, p.parent.name
        df = pd.read_csv(p)
        ids = set(df["row_id"])
        if ref_rows is None:
            ref_rows, ref_name = ids, f"{method}/{seed}"
        elif ids != ref_rows:
            raise SystemExit(f"[{scen_dir.name}] {method}/{seed} evaluated {len(ids)} flows but {ref_name} "
                             f"evaluated {len(ref_rows)}; all methods must replay the same rows.")
        for scen, (ps, es) in SCENARIOS.items():
            rows.append({"method": method, "seed": seed, "scenario": scen, **flow_summary(df, ps, es)})
        if method == baseline and seed == "seed" + str(C.SEEDS[0]):
            validation(df).to_csv(out_csv.with_name(f"validation_{scen_dir.name}.csv"), index=False)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out_csv.with_name(out_csv.stem + "_per_run.csv"), index=False)
    agg = []
    metrics = [c for c in per_run.columns if c not in ("method", "seed", "scenario")]
    for (m, s), g in per_run.groupby(["method", "scenario"]):
        row = {"method": m, "scenario": s, "seeds": len(g)}
        for k in metrics:
            ci = mean_ci(g[k].dropna()) if g[k].notna().any() else {"mean": np.nan, "ci": np.nan}
            row[k], row[k + "_ci95"] = ci["mean"], ci["ci"]
        agg.append(row)
    agg = pd.DataFrame(agg)
    ref = agg[agg["method"] == reference].set_index("scenario")["total_cost"]
    if not len(ref):
        print(f"[{scen_dir.name}] no '{reference}' runs: savings_pct left empty")
    agg["savings_pct"] = [100 * (1 - r.total_cost / ref.get(r.scenario, np.nan)) for r in agg.itertuples()]
    agg.to_csv(out_csv, index=False)
    return agg


def evaluate_all(ns3_dir: Path, res_dir: Path) -> None:
    for scen_dir in sorted(p for p in ns3_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        try:
            agg = evaluate(scen_dir, res_dir / f"ns3_summary_{scen_dir.name}.csv")
        except SystemExit as e:
            print(e)
            continue
        cols = [c for c in ["method", "seeds", "total_cost", "savings_pct", "slicing_cost", "shortfall_penalty",
                            "latency_penalty", "video_thr_mean", "video_underprovision_rate", "video_violation_rate",
                            "gaming_violation_rate", "decision_ms_mean"] if c in agg]
        print(f"\n=== {scen_dir.name} (balanced pricing; savings vs '{C.COST_REFERENCE}'; "
              f"'baseline' = oracle) ===")
        print(agg[agg["scenario"] == "balanced"][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns3-dir", type=Path, default=C.OUTPUT_DIR / "ns3")
    ap.add_argument("--out", type=Path, default=C.OUTPUT_DIR / "results")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    evaluate_all(a.ns3_dir, a.out)
