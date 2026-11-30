"""Constraint-based reporting of the ns-3 results (decision 2026-11-29).

Every method is judged against the SLA targets the CMDP agent is designed for
(config.ALLOWED_VIOLATION_RATE: video <= 5 %, gaming <= 2 % of flows violated), and cost
savings are compared among the methods that meet them. Cost alone is not used to rank
methods: a method that starves video (e.g. reserving the 1 Mbps slice for everything) can be
cheap while violating the video SLA for a quarter of the flows.

Reads  <results>/ns3_summary_<scenario>.csv   (written by evaluate_flows.py)
Writes <out>/constraint_table.csv              every scenario x pricing x method, with feasibility
       <out>/constraint_best.csv               cheapest method meeting each target, per scenario x pricing
       <out>/constraint_table_abstract.tex     main-test LaTeX table (balanced pricing)
       <out>/tradeoff_video.pdf / .png         savings vs video violation, one panel per scenario

  python3 -m evaluation.constraint_report --results outputs/results --out outputs/results
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

TARGET_VIDEO = C.ALLOWED_VIOLATION_RATE["video"]
TARGET_GAMING = C.ALLOWED_VIOLATION_RATE["gaming"]
SCENARIOS = ["abstract", "upf_edge", "scale_x2", "scale_x4", "dynamic", "nr_w1", "nr_w2", "nr_w3"]
SCEN_LABEL = {"abstract": "Main test", "upf_edge": "Edge UPF", "scale_x2": "2x users", "scale_x4": "4x users",
              "dynamic": "Dynamic", "nr_w1": "5G-LENA w1", "nr_w2": "5G-LENA w2", "nr_w3": "5G-LENA w3"}

LABEL = {"baseline": "Oracle", "static": "Static (largest slice)",
         "pure_jddqn": "Pure-JDDQN", "mtl_jddqn": "MTL-JDDQN", "cr_bddqn": "CR-BDDQN",
         "cr_bddqn_noforecast": "CR-BDDQN w/o forecast", "cr_bddqn_noshield": "CR-BDDQN w/o shield",
         "ucb": "UCB", "dsam": "DSAM", "cmma_ddqn": "CMMA-DDQN",
         "heur_nearest": "Nearest server", "heur_least_loaded": "Least loaded", "heur_random": "Random",
         "mt_dnn": "MT-EUA-DNN", "mt_lstm": "MT-EUA-LSTM", "mt_gru": "MT-EUA-GRU",
         "mt_transformer": "MT-EUA-Transformer", "mt_autoformer": "MT-EUA-Autoformer",
         "mt_fedformer": "MT-EUA-FEDformer", "mt_tft": "MT-EUA-TFT",
         "st_lsttn": "LSTTN", "st_stft": "STFT", "st_tft": "TFT"}


def group(m: str) -> str:
    if m in ("baseline", "static"):
        return "Reference"
    if m in ("pure_jddqn", "mtl_jddqn") or m.startswith("cr_bddqn"):
        return "Proposed DRL"
    if m in ("ucb", "dsam", "cmma_ddqn"):
        return "Literature DRL"
    if m.startswith("heur_"):
        return "Heuristic"
    return "Stage 1 forecaster"


def load(results: Path) -> pd.DataFrame:
    rows = []
    for s in SCENARIOS:
        p = results / f"ns3_summary_{s}.csv"
        if not p.exists():
            print(f"[skip] {p.name} not found")
            continue
        d = pd.read_csv(p)
        d.insert(0, "net_scenario", s)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["group"] = d["method"].map(group)
    d["label"] = d["method"].map(lambda m: LABEL.get(m, m))
    d["meets_video"] = d["video_violation_rate"] <= TARGET_VIDEO
    d["meets_gaming"] = d["gaming_violation_rate"] <= TARGET_GAMING
    d["meets_both"] = d["meets_video"] & d["meets_gaming"]
    return d


def table(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["net_scenario", "scenario", "method", "label", "group", "seeds", "total_cost", "total_cost_ci95",
            "savings_pct", "slicing_cost", "shortfall_penalty", "latency_penalty",
            "video_violation_rate", "video_violation_rate_ci95", "video_underprovision_rate",
            "video_rtt_violation_rate", "gaming_violation_rate", "gaming_violation_rate_ci95",
            "meets_video", "meets_gaming", "meets_both", "decision_ms_mean"]
    return d[[c for c in cols if c in d]].sort_values(["net_scenario", "scenario", "total_cost"])


def best(d: pd.DataFrame) -> pd.DataFrame:
    """Cheapest method meeting each target, among the non-oracle methods (the oracle is a bound)."""
    out = []
    real = d[d["method"] != "baseline"]
    for (ns, sc), g in real.groupby(["net_scenario", "scenario"]):
        row = {"net_scenario": ns, "scenario": sc}
        for key, col in (("video", "meets_video"), ("both", "meets_both")):
            f = g[g[col]].sort_values("total_cost")
            row[f"cheapest_meeting_{key}"] = f.iloc[0]["label"] if len(f) else "none"
            row[f"savings_pct_{key}"] = f.iloc[0]["savings_pct"] if len(f) else np.nan
            row[f"n_meeting_{key}"] = len(f)
        out.append(row)
    return pd.DataFrame(out)


def latex_abstract(d: pd.DataFrame, path: Path) -> None:
    g = d[(d["net_scenario"] == "abstract") & (d["scenario"] == "balanced")].copy()
    order = ["Reference", "Proposed DRL", "Literature DRL", "Heuristic", "Stage 1 forecaster"]
    g["o"] = g["group"].map(order.index)
    g = g.sort_values(["o", "total_cost"])
    pct = lambda v, ci: f"{100 * v:.1f} $\\pm$ {100 * ci:.1f}" if np.isfinite(ci) else f"{100 * v:.1f}"
    tick = lambda b: "\\checkmark" if b else "--"
    lines = ["\\begin{tabular}{llrrrc}", "\\toprule",
             "Group & Method & Savings vs static (\\%) & Video viol. (\\%) & Gaming viol. (\\%) & Meets targets \\\\",
             "\\midrule"]
    last = None
    for r in g.itertuples():
        grp = r.group if r.group != last else ""
        last = r.group
        sav = f"{r.savings_pct:.1f}"
        lines.append(f"{grp} & {r.label} & {sav} & {pct(r.video_violation_rate, r.video_violation_rate_ci95)} & "
                     f"{pct(r.gaming_violation_rate, r.gaming_violation_rate_ci95)} & {tick(r.meets_both)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              f"% targets: video <= {100 * TARGET_VIDEO:.0f}%, gaming <= {100 * TARGET_GAMING:.0f}% of flows violated; "
              "mean (+- 95% CI) over 5 seeds; balanced pricing; Oracle = recorded server + slice from the true demand/RTT."]
    path.write_text("\n".join(lines) + "\n")


# --- figure ------------------------------------------------------------------------------
# Categorical hues: the dataviz reference palette, first three slots (validated all-pairs for a
# scatter: CVD dE 12.6, normal 23.0). Contrast < 3:1 for two of them, so the figure carries
# direct labels and a marker shape per group, and constraint_table.csv is the table view.
HUE = {"Proposed DRL": "#257de0", "Literature DRL": "#f47230", "Heuristic": "#00b894",
       "Stage 1 forecaster": "#00b894", "Reference": "#666666"}
MARK = {"Proposed DRL": "o", "Literature DRL": "s", "Heuristic": "^", "Stage 1 forecaster": "v",
        "Reference": "D"}
DIRECT = {"baseline", "static", "pure_jddqn", "mtl_jddqn", "cr_bddqn"}


OFFSET = {"pure_jddqn": (-6, 14), "mtl_jddqn": (14, -16), "cr_bddqn": (8, -14), "baseline": (5, 4),
          "static": (5, 4)}
GROUP_ORDER = ["Proposed DRL", "Literature DRL", "Heuristic", "Stage 1 forecaster", "Reference"]
Y_LO, Y_HI = -60.0, 100.0


def figure(d: pd.DataFrame, out: Path) -> None:
    """Means over seeds (the 95% CIs are in constraint_table.csv / the LaTeX table: with 3 seeds
    they are wider than most panels). Points below Y_LO are drawn on the lower edge and labelled."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    b = d[(d["scenario"] == "balanced") & ~d["method"].isin(["cr_bddqn_noforecast", "cr_bddqn_noshield"])]
    scen = [s for s in SCENARIOS if s in set(b["net_scenario"])]
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 4.0), sharey=True, constrained_layout=True)
    handles = {}
    for ax, s in zip(axes.flat, scen):
        g = b[b["net_scenario"] == s].copy()
        xmax = max(6.0, 100 * float(g["video_violation_rate"].max()) * 1.15)
        ax.axvspan(100 * TARGET_VIDEO, xmax, color="#f2f2f2", zorder=0, lw=0)
        ax.axvline(100 * TARGET_VIDEO, color="#999999", lw=1, ls="--", zorder=1)
        g["y"] = g["savings_pct"].clip(lower=Y_LO + 4)
        for grp in GROUP_ORDER:
            h = g[g["group"] == grp]
            if h.empty:
                continue
            handles[grp] = ax.scatter(100 * h["video_violation_rate"], h["y"], marker=MARK[grp], s=26,
                                      color=HUE[grp], edgecolors="white", linewidths=0.8, zorder=3, label=grp)
        for r in g[g["method"].isin(DIRECT)].itertuples():
            ax.annotate(r.label.split(" (")[0], (100 * r.video_violation_rate, r.y),
                        xytext=OFFSET.get(r.method, (4, 3)), textcoords="offset points", fontsize=6.3,
                        color="#191919", zorder=4,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#999999", shrinkA=0, shrinkB=3))
        off = g[g["savings_pct"] < Y_LO + 4]
        if len(off):
            ax.annotate(f"off scale: {off['savings_pct'].max():.0f} to {off['savings_pct'].min():.0f}%",
                        (0.98, 0.03), xycoords="axes fraction", ha="right", va="bottom", fontsize=6,
                        color="#666666")
        ax.set_xlim(0, xmax)
        ax.set_ylim(Y_LO, Y_HI)
        ax.set_title(SCEN_LABEL[s], fontsize=8, color="#191919")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    fig.supxlabel("Video SLA violation (% of flows); shaded = above the 5% target", fontsize=8, color="#191919")
    fig.supylabel("Cost savings vs static over-provisioning (%)", fontsize=8, color="#191919")
    fig.legend([handles[k] for k in GROUP_ORDER if k in handles], [k for k in GROUP_ORDER if k in handles],
               loc="outside upper center", ncol=5, frameon=False, fontsize=7)
    fig.savefig(out / "tradeoff_video.pdf")
    fig.savefig(out / "tradeoff_video.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=C.OUTPUT_DIR / "results")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.results
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.results)
    table(d).to_csv(out / "constraint_table.csv", index=False)
    bst = best(d)
    bst.to_csv(out / "constraint_best.csv", index=False)
    latex_abstract(d, out / "constraint_table_abstract.tex")
    figure(d, out)
    print(f"targets: video <= {100 * TARGET_VIDEO:.0f}%, gaming <= {100 * TARGET_GAMING:.0f}%\n")
    print(bst.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
