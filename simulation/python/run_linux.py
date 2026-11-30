"""LINUX (Ubuntu VM, inside the ns-3 tree as <ns-3>/edge_slice): ns-3 runs, agents, evaluation.

  python3 run_linux.py check            # artifacts, replay files, ns-3 binary, 5G-LENA present?
  python3 run_linux.py prep             # build outputs/replay/* from the dataset + Windows split
  python3 run_linux.py smoke            # short end-to-end test (a few thousand rows, + 5G-LENA)
  python3 run_linux.py smoke-learn      # every learning agent: 1 tiny training + 1 tiny test episode
  python3 run_linux.py run --plan core --jobs 7   # the chosen scope (see stage_run_core)
  python3 run_linux.py run              # every method x seed on every evaluation scenario
  python3 run_linux.py evaluate         # outputs/results/*.csv
  python3 run_linux.py all              # prep + run + evaluate

Options for run:
  --methods a b ...   subset (default: all; see METHODS below)
  --seeds 11 23       subset of config.SEEDS
  --scenarios ...     subset of the evaluation scenarios (default: all abstract ones)
  --with-nr           also run the 5G-LENA windows (config.NR_METHODS x config.NR_SEEDS)
  --nr-only           only the 5G-LENA windows (learning agents are retrained first)
  --jobs N            run N (method, seed) jobs in parallel (each needs ~1 CPU core + RAM)
  --dry-run           print the commands only
A job is skipped when all its scenario outputs exist, so an interrupted run can be restarted.

Every learning agent is trained in the abstract network on random TRAIN_WINDOW_HOURS blocks of
the training rows (TRAIN_EPISODES episodes), then evaluated without exploration on each scenario.
Methods that do not learn (baseline, Stage 1, heuristics) are only evaluated.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

MT_EUA = ["mt_dnn", "mt_lstm", "mt_gru", "mt_transformer", "mt_autoformer", "mt_fedformer", "mt_tft"]
ABLATION_ST = [f"{m}_st" for m in MT_EUA]
SOTA_FORECASTERS = ["st_lsttn", "st_stft", "st_tft"]
STAGE1 = MT_EUA + ABLATION_ST + SOTA_FORECASTERS
HEURISTICS = ["heur_random", "heur_nearest", "heur_least_loaded"]
LEARNERS = ["ucb", "dsam", "cmma_ddqn", "pure_jddqn", "mtl_jddqn", "cr_bddqn", "cr_bddqn_noshield",
            "cr_bddqn_noforecast"]
REFERENCES = ["baseline", "static"]          # decided inside ns-3 (no Python agent)
METHODS = REFERENCES + STAGE1 + HEURISTICS + LEARNERS

REPLAY = C.REPLAY_DIR
NS3_OUT = C.OUTPUT_DIR / "ns3"
FAIL_LOG = C.OUTPUT_DIR / "failures.log"


# ---------------------------------------------------------------------------
# scenarios
# ---------------------------------------------------------------------------
def eval_scenarios(with_nr: bool, nr_only: bool):
    sc = {
        "abstract": {"rows": "replay_test.csv", "net": "abstract", "args": {}},
        "upf_edge": {"rows": "replay_test.csv", "net": "abstract", "args": {"upf": "edge"}},
        "dynamic": {"rows": "replay_test.csv", "net": "abstract", "args": dict(C.DYNAMIC_ARGS)},
    }
    for k in C.USER_SCALES:
        if k > 1:
            sc[f"scale_x{k}"] = {"rows": f"replay_test_x{k}.csv", "net": "abstract", "args": {}}
    if nr_only:
        sc = {}
    if with_nr or nr_only:
        wins = json.loads((REPLAY / "windows.json").read_text()) if (REPLAY / "windows.json").exists() else []
        for w in wins:
            sc[f"nr_{w['name']}"] = {"rows": "replay_test.csv", "net": "nr", "args": dict(C.NR_ARGS),
                                    "t_start": w["t_start"], "t_end": w["t_end"]}
    return sc


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def ns3_binary() -> Path | None:
    hits = sorted(p for p in (C.NS3_DIR / "build" / "scratch").glob("*orchestrator*")
                  if p.is_file() and p.stat().st_mode & 0o111)
    return hits[-1] if hits else None


def learns(method: str) -> bool:
    return method in LEARNERS


def agent_cmd(method: str, seed: int, port: int):
    out = str(C.OUTPUT_DIR / "drl")
    base = [sys.executable, "-u"]
    if method.startswith("heur_"):
        return base + ["-m", "drl.heuristics", "--kind", method[5:], "--seed", str(seed), "--out", out,
                       "--port", str(port)]
    if method in STAGE1:
        return base + ["-m", "drl.stage1", "--model", method, "--seed", str(seed), "--out", out,
                       "--port", str(port)]
    if method.startswith("cr_bddqn"):
        flags = {"cr_bddqn_noshield": ["--no-shield"], "cr_bddqn_noforecast": ["--no-forecast"]}.get(method, [])
        return base + ["-m", "drl.cr_bddqn", "--seed", str(seed), "--out", out, "--port", str(port)] + flags
    return base + ["-m", f"drl.{method}", "--seed", str(seed), "--out", out, "--port", str(port)]


def ns3_cmd(binary, method, port, seed, episode, training, rows, out, net, args, t_start=-1, t_end=-1,
            max_rows=0):
    cmd = [str(binary), f"--agent={method}", f"--port={port}", f"--seed={seed}", f"--episode={episode}",
           f"--training={1 if training else 0}", f"--rows-file={REPLAY / rows}",
           f"--servers-file={REPLAY / 'servers.csv'}", f"--users-file={REPLAY / 'users.csv'}",
           f"--out={out}", f"--net={net}", f"--t-start={t_start}", f"--t-end={t_end}"]
    if max_rows:
        cmd.append(f"--max-rows={max_rows}")
    merged = {**C.NS3_COMMON_ARGS, **args}
    cmd += [f"--{k}={v}" for k, v in merged.items()]
    return cmd


def train_windows(seed: int):
    times = np.sort(pd.read_csv(REPLAY / "replay_train.csv", usecols=["time_s"])["time_s"].to_numpy())
    h = int(C.TRAIN_WINDOW_HOURS * 3600)
    out = []
    for ep in range(1, C.TRAIN_EPISODES + 1):
        rng = np.random.default_rng(seed * 1000 + ep)
        best = None
        for _ in range(50):
            t0 = int(rng.integers(0, max(1, 86400 - h)))
            n = int(np.searchsorted(times, t0 + h) - np.searchsorted(times, t0))
            if best is None or n > best[2]:
                best = (t0, t0 + h, n)
            if n >= 5000:
                break
        out.append(best)
    return out


# ---------------------------------------------------------------------------
# one job = one (method, seed)
# ---------------------------------------------------------------------------
def scen_out(scen, method, seed):
    return NS3_OUT / scen / method / f"seed{seed}"


def done(out: Path) -> bool:
    return (out / "flow_metrics.csv").exists() and (out / "run_info.json").exists()


def run(cmd, log: Path, dry: bool):
    if dry:
        print("   ", " ".join(map(str, cmd)))
        return
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        r = subprocess.run(cmd, cwd=C.NS3_DIR, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"ns-3 exited with {r.returncode}; see {log}")


def job(method, seed, scens, port, binary, dry):
    todo = {s: v for s, v in scens.items() if not done(scen_out(s, method, seed))}
    if not todo:
        print(f"[{method} seed {seed}] all scenarios done, skipping", flush=True)
        return
    proc = None
    t0 = time.time()
    try:
        if method not in REFERENCES:
            cmd = agent_cmd(method, seed, port)
            if dry:
                print(f"[{method} seed {seed}] agent:", " ".join(cmd))
            else:
                alog = C.OUTPUT_DIR / "drl" / method / f"seed{seed}" / "agent.log"
                alog.parent.mkdir(parents=True, exist_ok=True)
                proc = subprocess.Popen(cmd, cwd=C.ROOT, stdout=alog.open("w"), stderr=subprocess.STDOUT)
        if learns(method):
            for ep, (a, b, n) in enumerate(train_windows(seed), start=1):
                out = NS3_OUT / "_train" / method / f"seed{seed}" / f"ep{ep:02d}"
                print(f"[{method} seed {seed}] train episode {ep}: t=[{a},{b}) ~{n} rows", flush=True)
                run(ns3_cmd(binary, method, port, seed, ep, True, "replay_train.csv", out, "abstract", {}, a, b),
                    out / "ns3.log", dry)
                if not dry:
                    (out / "flow_metrics.csv").unlink(missing_ok=True)       # keep run_info + log only
        errors = []
        for k, (scen, spec) in enumerate(todo.items()):
            out = scen_out(scen, method, seed)
            print(f"[{method} seed {seed}] evaluate on {scen}", flush=True)
            try:                       # one failed scenario must not cost the others (or the training)
                run(ns3_cmd(binary, method, port, seed, C.TRAIN_EPISODES + 1 + k, False, spec["rows"], out,
                            spec["net"], spec["args"], spec.get("t_start", -1), spec.get("t_end", -1)),
                    out / "ns3.log", dry)
            except RuntimeError as e:
                print(f"[{method} seed {seed}] {scen} FAILED: {e}", flush=True)
                errors.append(f"{scen}: {e}")
        print(f"[{method} seed {seed}] finished in {(time.time() - t0) / 60:.1f} min", flush=True)
        if errors:
            raise RuntimeError("; ".join(errors))
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


def available_stage1(method, seed):
    d = C.ARTIFACTS_DIR / "mtl" / method / f"seed{seed}"
    return d.exists() and any(d.glob("*.onnx"))


def stage_run(a):
    binary = ns3_binary()
    if binary is None and not a.dry_run:
        raise SystemExit("orchestrator binary not found under build/scratch: run ./ns3 build first")
    scens = eval_scenarios(a.with_nr, a.nr_only)
    if a.scenarios:
        scens = {k: v for k, v in scens.items() if k in a.scenarios}
    if a.plan == "core":
        return stage_run_core(a, binary)
    jobs = []
    for method in a.methods:
        for seed in a.seeds:
            s = dict(scens)
            if method not in C.NR_METHODS or seed not in C.NR_SEEDS:
                s = {k: v for k, v in s.items() if v["net"] != "nr"}
            if not s:
                continue
            if method in STAGE1 and not available_stage1(method, seed):
                print(f"[{method} seed {seed}] no ONNX artifact, skipping")
                continue
            jobs.append((method, seed, s))
    print(f"{len(jobs)} jobs, scenarios: {', '.join(scens)}", flush=True)
    run_jobs(jobs, binary, a)


# Core plan (chosen 2026-11-22): every method on the main test set with all seeds; the extra
# scenarios (UPF edge, dynamic, x2/x4 users, 5G-LENA) only for the key methods with 3 seeds.
# The single-task ablations are compared offline (mtl_summary.csv) and not simulated.
CORE_METHODS = ["baseline", "static", "mt_gru", "heur_nearest", "heur_least_loaded", "ucb", "dsam", "cmma_ddqn",
                "pure_jddqn", "mtl_jddqn", "cr_bddqn"]
CORE_SEEDS = C.SEEDS[:3]


def stage_run_core(a, binary):
    scens = eval_scenarios(with_nr=True, nr_only=False)
    jobs = []
    for method in [m for m in METHODS if m not in ABLATION_ST]:
        for seed in C.SEEDS:
            if method in CORE_METHODS and seed in CORE_SEEDS:
                s = dict(scens)
                if method not in C.NR_METHODS or seed not in C.NR_SEEDS:
                    s = {k: v for k, v in s.items() if v["net"] != "nr"}
            else:
                s = {"abstract": scens["abstract"]}
            if method in STAGE1 and not available_stage1(method, seed):
                continue
            jobs.append((method, seed, s))
    # longest jobs first (learners with all scenarios), so the parallel pool does not end on a long tail
    jobs.sort(key=lambda j: (-(learns(j[0])), -len(j[2])))
    n_runs = sum(len(s) for _, _, s in jobs)
    print(f"core plan: {len(jobs)} jobs, {n_runs} evaluation runs", flush=True)
    run_jobs(jobs, binary, a)


def run_jobs(jobs, binary, a):
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = {ex.submit(job, m, sd, s, 6000 + 10 * i, binary, a.dry_run): (m, sd)
                for i, (m, sd, s) in enumerate(jobs)}
        for fu in as_completed(futs):
            m, sd = futs[fu]
            try:
                fu.result()
            except Exception as e:                    # noqa: BLE001 - keep the queue going
                msg = f"{time.strftime('%F %T')} {m} seed {sd}: {e}\n{traceback.format_exc()}\n"
                print(msg, flush=True)
                FAIL_LOG.parent.mkdir(parents=True, exist_ok=True)
                with FAIL_LOG.open("a") as f:
                    f.write(msg)


# ---------------------------------------------------------------------------
# other stages
# ---------------------------------------------------------------------------
def stage_check(_):
    missing = []
    for p in ["split/row_split.csv", "split/scaler.json", "split/server_index.json", "split/feature_layout.json"]:
        if not (C.ARTIFACTS_DIR / p).exists():
            missing.append(f"artifacts/{p}")
    for m in STAGE1 + ["forecaster_gru2", "sdf_mtl"]:
        seeds = [s for s in C.SEEDS if not available_stage1(m, s)]
        if seeds and m != "mt_tft_st":
            missing.append(f"artifacts/mtl/{m}  (seeds {', '.join(map(str, seeds))})")
    if not C.DATASET_CSV.exists():
        missing.append(str(C.DATASET_CSV))
    for f in ["replay_train.csv", "replay_test.csv", "servers.csv", "users.csv", "windows.json"]:
        if not (REPLAY / f).exists():
            missing.append(f"outputs/replay/{f}  (run: python3 run_linux.py prep)")
    b = ns3_binary()
    print("ns-3 orchestrator binary:", b or "NOT BUILT (cp ns-3/orchestrator.cc scratch/ && ./ns3 build)")
    nr = (C.NS3_DIR / "contrib" / "nr").exists()
    print("5G-LENA (contrib/nr):", "present" if nr else "MISSING (--net=nr unavailable)")
    try:
        import onnxruntime  # noqa: F401
        print("onnxruntime: ok")
    except ImportError:
        missing.append("python package onnxruntime")
    try:
        import tensorflow as tf
        print("tensorflow:", tf.__version__)
    except ImportError:
        missing.append("python package tensorflow (needed by the DRL agents)")
    print("all inputs present" if not missing else "MISSING:\n  " + "\n  ".join(missing))


def stage_prep(_):
    subprocess.run([sys.executable, "prep_replay.py"], cwd=C.ROOT, check=True)


def stage_smoke(a):
    binary = ns3_binary()
    if binary is None:
        raise SystemExit("build the orchestrator first")
    root = C.OUTPUT_DIR / "smoke"
    shutil.rmtree(root, ignore_errors=True)
    tests = [("baseline", "abstract", 3000), ("heur_nearest", "abstract", 3000), ("mt_gru", "abstract", 3000)]
    if (C.NS3_DIR / "contrib" / "nr").exists():
        tests += [("baseline", "nr", 400), ("heur_nearest", "nr", 400)]
    wins = json.loads((REPLAY / "windows.json").read_text())
    root.mkdir(parents=True, exist_ok=True)
    for i, (method, net, rows) in enumerate(tests):
        port = 5900 + i
        out = root / f"{net}_{method}"
        proc = None
        if method != "baseline":
            log = (root / f"{net}_{method}_agent.log").open("w")
            proc = subprocess.Popen(agent_cmd(method, C.SEEDS[0], port), cwd=C.ROOT, stdout=log,
                                    stderr=subprocess.STDOUT)
        t_start, t_end = (wins[0]["t_start"], wins[0]["t_end"]) if net == "nr" else (-1, -1)
        args = dict(C.NR_ARGS) if net == "nr" else {}
        t0 = time.time()
        try:
            run(ns3_cmd(binary, method, port, C.SEEDS[0], 1, False, "replay_test.csv", out, net, args,
                        t_start, t_end, max_rows=rows), out / "ns3.log", False)
        finally:
            if proc is not None:
                proc.terminate()
        df = pd.read_csv(out / "flow_metrics.csv")
        info = json.loads((out / "run_info.json").read_text())
        print(f"{net:8s} {method:14s} {len(df):5d} flows  failed {df['failed'].mean():.3f}  "
              f"thr {df['throughput_mbps'].mean():6.2f} Mbps  rtt med {df['rtt_ms'].median():6.1f} ms "
              f"(trace {df['trace_artt'].median():5.1f})  wall {time.time() - t0:6.1f} s  "
              f"unmatched rx {info['unmatched_rx_packets']}", flush=True)


def stage_smoke_learn(_):
    """Short check of every learning agent: 1 tiny training episode + 1 tiny evaluation."""
    binary = ns3_binary()
    root = C.OUTPUT_DIR / "smoke_learn"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    seed = C.SEEDS[0]
    a, b, _ = train_windows(seed)[0]
    for i, method in enumerate(LEARNERS):
        port = 5950 + i
        log = (root / f"{method}_agent.log").open("w")
        proc = subprocess.Popen(agent_cmd(method, seed, port) + ["--out", str(root / "drl")], cwd=C.ROOT,
                                stdout=log, stderr=subprocess.STDOUT)
        t0 = time.time()
        try:
            run(ns3_cmd(binary, method, port, seed, 1, True, "replay_train.csv", root / method / "train",
                        "abstract", {}, a, b, max_rows=1500), root / method / "train" / "ns3.log", False)
            run(ns3_cmd(binary, method, port, seed, 2, False, "replay_test.csv", root / method / "test",
                        "abstract", {}, max_rows=1500), root / method / "test" / "ns3.log", False)
            df = pd.read_csv(root / method / "test" / "flow_metrics.csv")
            print(f"{method:20s} OK   {time.time() - t0:6.1f} s  test flows {len(df)}  failed {df['failed'].mean():.3f}  "
                  f"slices {df['slice'].nunique()}  decision ms {df['decision_ms'].mean():.2f}", flush=True)
        except Exception as e:                        # noqa: BLE001
            print(f"{method:20s} FAILED: {e}  (agent log: {root / (method + '_agent.log')})", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


def stage_evaluate(_):
    from evaluation.convergence import convergence
    from evaluation.evaluate_flows import evaluate_all
    res = C.OUTPUT_DIR / "results"
    res.mkdir(parents=True, exist_ok=True)
    evaluate_all(NS3_OUT, res)
    convergence(C.OUTPUT_DIR / "drl", res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "prep", "smoke", "smoke-learn", "run", "evaluate", "all"])
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--scenarios", nargs="+", default=None)
    ap.add_argument("--with-nr", action="store_true")
    ap.add_argument("--nr-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plan", choices=["core"], default=None,
                    help="core: all methods on the main test, extra scenarios + 5G-LENA for key methods x 3 seeds")
    a = ap.parse_args()
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stages = {"check": stage_check, "prep": stage_prep, "smoke": stage_smoke, "smoke-learn": stage_smoke_learn,
              "run": stage_run,
              "evaluate": stage_evaluate}
    for s in (["prep", "run", "evaluate"] if a.stage == "all" else [a.stage]):
        stages[s](a)


if __name__ == "__main__":
    main()
