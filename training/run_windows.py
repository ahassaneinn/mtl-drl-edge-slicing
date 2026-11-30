"""WINDOWS: offline training of every supervised model.

  python run_windows.py check        # environment, GPU, packages, dataset path (nothing is trained)
  python run_windows.py split        # leak-free split + exports (row split, scaler, server map)
  python run_windows.py bo           # Bayesian optimisation per model (validation split only)
  python run_windows.py train        # best config x 5 seeds: test metrics, ONNX, Keras
  python run_windows.py ablation     # single-task versions of the 7 MT-EUA backbones
  python run_windows.py summarize    # outputs/results/mtl_summary.csv (mean +- 95% CI)
  python run_windows.py all          # check + everything above, in order; safe to restart

Options:
  --models mt_gru sdf_mtl   only these models (default: all 12)
  --trials 10               BO trials per model (default: config.BO_TRIALS = 40)
  --smoke                   quick end-to-end test: 5% of users per service, 2 trials, 2 epochs,
                            written to outputs/smoke (never mixes with real results)

Memory: every BO chunk (config.BO_CHUNK = 10 trials) and every training seed runs in a
fresh Python process that exits when done, so memory cannot build up over a multi-day
run. This script only launches and supervises those processes.

Everything is resumable: stop any time (Ctrl+C) and run the same command again. BO
continues from outputs/mtl/bo/bo.sqlite3 (crashed trials are re-run) and seeds that
already have results.json are skipped. All console output is also appended to
outputs/run_log.txt, and on Windows the PC is kept awake while the script runs.

Hand-off to Linux: copy outputs/split and outputs/mtl to the Linux machine (simulation/setup_vm.sh --artifacts)
(see the top-level README).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

MT_EUA = ["mt_dnn", "mt_lstm", "mt_gru", "mt_transformer", "mt_autoformer", "mt_fedformer", "mt_tft"]
SOTA = ["st_lsttn", "st_stft", "st_tft"]
OTHERS = ["forecaster_gru2", "sdf_mtl"]
ALL_MODELS = MT_EUA + SOTA + OTHERS


USER_FRACTION = None  # set by --smoke
_DS = {}


def _dataset(flat: bool = False, export: bool = False):
    """Build the leak-free dataset (deterministic, so every process gets the same split).
    Only the split stage writes the exports."""
    from common import data
    if "seq" not in _DS:
        _DS["seq"] = data.build_dataset(user_fraction=USER_FRACTION,
                                        out_dir=C.OUTPUT_DIR / "split" if export else None)
    if not flat:
        return _DS["seq"]
    if "flat" not in _DS:                      # DNN: most recent observation only, same targets
        ds = dict(_DS["seq"])
        for seg in ("train", "val", "test"):
            ds[seg] = {**ds[seg], "X": ds[seg]["X"][:, -1, :]}
        _DS["flat"] = ds
    return _DS["flat"]


def _log_failure(label, text):
    log = C.OUTPUT_DIR / "failures.log"
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.ctime()} {label}\n{text}\n")
    print(f"!!! {label} FAILED; details in {log}", flush=True)


def stage_split(_):
    from common import data
    ds = _dataset(export=True)
    report = {seg: {"windows": int(len(ds[seg]["X"])), **data.persistence_metrics(ds[seg])}
              for seg in ("train", "val", "test")}
    (C.OUTPUT_DIR / "split" / "split_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------
# Child process: does the actual work for ONE model (one BO chunk or one seed)
# ---------------------------------------------------------------------------
EXIT_DONE, EXIT_ERROR, EXIT_MORE = 0, 1, 3


def child_main(a) -> int:
    from mtl import trainer, sdf_mtl
    m = a.models[0]
    ds = _dataset(m == "mt_dnn")
    out = C.OUTPUT_DIR / "mtl"
    try:
        if a.stage == "bo":
            if m == "sdf_mtl":
                best = sdf_mtl.run_bo(ds, out, n_trials=a.trials, max_new=a.chunk)
            else:
                best = trainer.run_bo(m, ds, out, single_task=a.single_task, n_trials=a.trials,
                                      max_new=a.chunk)
            return EXIT_DONE if best is not None else EXIT_MORE
        seed = a.seeds[0]
        if m == "sdf_mtl":
            sdf_mtl.train_and_evaluate(ds, out, seed)
        else:
            trainer.train_and_evaluate(m, ds, out, seed, single_task=a.single_task)
        return EXIT_DONE
    except KeyboardInterrupt:
        raise
    except Exception:                          # noqa: BLE001
        import traceback
        kind = "BO" if a.stage == "bo" else f"train seed {a.seeds[0]}"
        _log_failure(f"{kind} {m}{' (single-task)' if a.single_task else ''}", traceback.format_exc())
        return EXIT_ERROR


# ---------------------------------------------------------------------------
# Parent process: launches one child per BO chunk / per seed and supervises
# ---------------------------------------------------------------------------
def _run_child(a, stage, model, single_task=False, seed=None):
    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), stage, "--child",
           "--models", model, "--trials", str(a.trials)]
    if single_task:
        cmd.append("--single-task")
    if seed is not None:
        cmd += ["--seeds", str(seed)]
    if a.smoke:
        cmd.append("--smoke")
    sys.stdout.flush()
    return subprocess.call(cmd, cwd=str(Path(__file__).resolve().parent))


def _tag(m, single_task):
    return m + ("_st" if single_task else "")


def _bo_model(a, m, single_task=False):
    """Run BO for one model in chunks, each in a fresh process. True when finished."""
    label = f"BO {m}{' (single-task)' if single_task else ''}"
    print(f"=== {label} ({a.trials} trials, {C.BO_CHUNK} per process)", flush=True)
    t0, crashes = time.time(), 0
    max_launches = 2 * (-(-2 * a.trials // C.BO_CHUNK)) + 2
    for _ in range(max_launches):
        rc = _run_child(a, "bo", m, single_task)
        if rc == EXIT_DONE:
            print(f"--- {label} done in {(time.time() - t0) / 60:.1f} min", flush=True)
            return True
        if rc == EXIT_MORE:
            crashes = 0
            continue
        crashes += 1
        if rc != EXIT_ERROR:                   # the process died without logging (e.g. killed)
            _log_failure(label, f"BO process exited with code {rc}")
        if crashes >= 2:
            break
    print(f"!!! {label} not finished; moving on", flush=True)
    return False


def _train_model(a, m, single_task=False):
    tag = _tag(m, single_task)
    if not (C.OUTPUT_DIR / "mtl" / "bo" / f"{tag}_best.json").exists():
        _log_failure(f"train {tag}", "skipped: BO for this model has not finished (no best parameters)")
        return
    for seed in a.seeds:
        label = f"train {m}{' (single-task)' if single_task else ''} seed {seed}"
        if (C.OUTPUT_DIR / "mtl" / tag / f"seed{seed}" / "results.json").exists():
            print(f"=== {label}: already done, skipped", flush=True)
            continue
        print(f"=== {label}", flush=True)
        t0 = time.time()
        rc = _run_child(a, "train", m, single_task, seed)
        if rc == EXIT_DONE:
            print(f"--- {label} done in {(time.time() - t0) / 60:.1f} min", flush=True)
        elif rc != EXIT_ERROR:
            _log_failure(label, f"training process exited with code {rc}")


def stage_bo(a):
    failed = [m for m in a.models if not _bo_model(a, m)]
    print(f"BO finished. Not finished: {failed or 'none'}", flush=True)


def stage_train(a):
    for m in a.models:
        _train_model(a, m)


# Single-task versions that already exist as literature models: same backbone, search
# space, loss and trainer, so the ablation reuses them instead of training them twice.
ABLATION_SAME_AS = {"mt_tft": "st_tft"}


def stage_ablation(a):
    for m in [m for m in a.models if m in MT_EUA]:
        if m in ABLATION_SAME_AS:
            print(f"=== ablation {m}: identical to {ABLATION_SAME_AS[m]} (single-task TFT); "
                  f"its results are reused, not retrained", flush=True)
            continue
        if _bo_model(a, m, single_task=True):
            _train_model(a, m, single_task=True)


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)):
            out[f"{prefix}{k}"] = v
    return out


def stage_summarize(_):
    from common.metrics import mean_ci
    rows = [dict(model=p.parent.parent.name, **_flatten(json.loads(p.read_text())))
            for p in (C.OUTPUT_DIR / "mtl").glob("*/seed*/results.json")]
    if not rows:
        raise SystemExit("no results yet")
    df = pd.DataFrame(rows)
    out = []
    for m, g in df.groupby("model"):
        row = {"model": m, "seeds": len(g)}
        for k in g.columns.drop(["model", "seed"], errors="ignore"):
            if pd.api.types.is_numeric_dtype(g[k]):
                ci = mean_ci(g[k].dropna())
                row[k], row[k + "_ci95"] = ci["mean"], ci["ci"]
        out.append(row)
    path = C.OUTPUT_DIR / "results" / "mtl_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(path, index=False)
    print(f"wrote {path}")


class _Tee:
    """Write console output to the screen and to outputs/run_log.txt."""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):               # isatty, encoding, fileno ... from the console
        return getattr(self.stream, name)


def _start_logging():
    log = open(C.OUTPUT_DIR / "run_log.txt", "a", encoding="utf-8", buffering=1)
    if "--child" not in sys.argv:
        log.write(f"\n\n######## {time.ctime()}  {' '.join(sys.argv)}\n")
    sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)


def _keep_awake():
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # no sleep while running
        except Exception:                      # noqa: BLE001
            pass


def _env_report():
    import importlib.util
    import platform
    print(f"Python {platform.python_version()} ({sys.executable})", flush=True)
    print(f"Dataset: {C.DATASET_CSV} -> {'found' if Path(C.DATASET_CSV).exists() else 'MISSING'}", flush=True)
    print(f"Outputs: {C.OUTPUT_DIR}", flush=True)
    missing = [p for p in ("tensorflow", "optuna", "numpy", "pandas", "scipy", "sklearn")
               if importlib.util.find_spec(p) is None]
    if importlib.util.find_spec("tf2onnx") is None:
        print("tf2onnx: not installed (optional; ONNX copies are skipped, .keras models are still saved)")
    if "tensorflow" not in missing:
        import tensorflow as tf
        print(f"TensorFlow {tf.__version__} | GPUs: {tf.config.list_physical_devices('GPU') or 'none (CPU)'}",
              flush=True)
    if missing:
        raise SystemExit(f"Missing packages: {' '.join(missing)}  ->  pip install "
                         + " ".join("scikit-learn" if m == "sklearn" else m for m in missing))
    if not Path(C.DATASET_CSV).exists():
        raise SystemExit("Dataset not found: put the .csv in data/ or set EDGE_SLICE_DATASET")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "split", "bo", "train", "ablation", "summarize", "all"])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--trials", type=int, default=C.BO_TRIALS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=C.SEEDS)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)        # internal
    ap.add_argument("--single-task", action="store_true", help=argparse.SUPPRESS)  # internal
    a = ap.parse_args()
    a.chunk = C.BO_CHUNK
    if a.smoke:
        global USER_FRACTION
        USER_FRACTION = 0.05
        a.trials = 2
        if not a.child:
            a.seeds = C.SEEDS[:1]
        C.OUTPUT_DIR = C.OUTPUT_DIR / "smoke"
        C.BO_EPOCHS = C.MAX_EPOCHS = 2
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _start_logging()
    if a.child:
        sys.exit(child_main(a))
    _keep_awake()
    _env_report()
    if a.stage == "check":
        print("Environment OK.")
        return
    t0 = time.time()
    stages = {"split": stage_split, "bo": stage_bo, "train": stage_train,
              "ablation": stage_ablation, "summarize": stage_summarize}
    for s in (["split", "bo", "train", "ablation", "summarize"] if a.stage == "all" else [a.stage]):
        print(f"\n######## stage {s}  ({time.ctime()})", flush=True)
        stages[s](a)
    print(f"\nAll requested stages finished in {(time.time() - t0) / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
