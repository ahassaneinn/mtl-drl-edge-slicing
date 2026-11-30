"""Seeding, logging, timing and ONNX export helpers."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Dict

import numpy as np


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        import config as C
        if getattr(C, "DETERMINISTIC_OPS", False):      # can raise on some GPU kernels
            tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def save_json(obj: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


def append_csv_row(path: Path, row: Dict) -> None:
    """Append one row to a CSV log (header written once). Used for per-epoch / per-episode logs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8") as f:
        if new:
            f.write(",".join(row.keys()) + "\n")
        f.write(",".join(str(v) for v in row.values()) + "\n")


def append_jsonl(path: Path, row: Dict) -> None:
    """Append one JSON object per line (columns may differ between rows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=float) + "\n")


def inference_latency_ms(model, sample: np.ndarray, warmup: int = 20, runs: int = 200) -> Dict[str, float]:
    """Per-request latency (batch of 1) measured with a compiled tf.function."""
    import tensorflow as tf
    fn = tf.function(lambda x: model(x, training=False))
    x = tf.constant(sample[None, ...])
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(x)
        times.append((time.perf_counter() - t0) * 1e3)
    t = np.array(times)
    return {"mean_ms": float(t.mean()), "p50_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95))}


def predict_np(model, X, batch_size: int = 4096):
    """Batched inference by calling the model directly, without Keras predict().

    In TF 2.10, calling model.predict() thousands of times in one process (once per
    epoch per BO trial) builds a new input pipeline each time and leaks host memory.
    Returns the same structure as predict(): array, list of arrays, or dict of arrays."""
    import tensorflow as tf
    chunks = []
    for i in range(0, len(X), batch_size):
        out = model(tf.constant(X[i:i + batch_size]), training=False)
        if isinstance(out, dict):
            chunks.append({k: v.numpy() for k, v in out.items()})
        elif isinstance(out, (list, tuple)):
            chunks.append([v.numpy() for v in out])
        else:
            chunks.append(out.numpy())
    first = chunks[0]
    if isinstance(first, dict):
        return {k: np.concatenate([c[k] for c in chunks]) for k in first}
    if isinstance(first, list):
        return [np.concatenate([c[j] for c in chunks]) for j in range(len(first))]
    return np.concatenate(chunks)


def memory_gb() -> float:
    """Resident memory of this process in GB (0 if psutil is not installed)."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e9
    except Exception:                          # noqa: BLE001
        return 0.0


def save_model(model, path: Path) -> None:
    """Save the trained model without ever stopping the run.

    1. The normal file (`.keras`; in Keras 2 this is HDF5, which keys weights by
       name and fails when nested layers share weight names, e.g. TFT).
    2. Otherwise a TensorFlow SavedModel folder `<name>_savedmodel` (keyed by the
       object graph, so duplicate names do not matter; loadable for inference with
       tf.saved_model.load on the VM).
    3. Otherwise the weights alone as a TensorFlow checkpoint `<name>_weights`.
    Any fallback is explained in `<name>.save_failed.txt`."""
    import shutil
    path = Path(path)
    try:
        model.save(path)
        return
    except Exception as e:                     # noqa: BLE001
        notes = [f"{path.name}: {type(e).__name__}: {e}"]
    if path.is_dir():                          # remove a half-written file or folder
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()
    saved_as = None
    try:
        sm = path.with_name(path.stem + "_savedmodel")
        model.save(str(sm), save_format="tf")
        saved_as = sm.name
    except Exception as e:                     # noqa: BLE001
        notes.append(f"SavedModel: {type(e).__name__}: {e}")
        try:
            ck = path.with_name(path.stem + "_weights")
            model.save_weights(str(ck))        # no .h5 suffix -> TF checkpoint format
            saved_as = ck.name + " (weights only)"
        except Exception as e2:                # noqa: BLE001
            notes.append(f"weights: {type(e2).__name__}: {e2}")
    notes.append(f"saved as: {saved_as or 'NOTHING (results.json is still written)'}")
    path.with_suffix(".save_failed.txt").write_text("\n".join(notes) + "\n")
    print(f"[warn] {path.name} could not be saved normally; saved as {saved_as}", flush=True)


def export_onnx(model, input_shape, path: Path, opset: int = 13) -> bool:
    """Best effort: the .keras model is the primary artifact, ONNX is the portable fallback
    for the Linux VM. A failed export is logged next to the model and never stops training."""
    try:
        import tensorflow as tf
        import tf2onnx
        spec = (tf.TensorSpec((None,) + tuple(input_shape), tf.float32, name="input"),)
        tf2onnx.convert.from_keras(model, input_signature=spec, opset=opset, output_path=str(path))
        return True
    except Exception as e:                     # noqa: BLE001
        Path(path).with_suffix(".onnx_failed.txt").write_text(f"{type(e).__name__}: {e}\n")
        print(f"[warn] ONNX export failed for {Path(path).name}: {e}", flush=True)
        return False
