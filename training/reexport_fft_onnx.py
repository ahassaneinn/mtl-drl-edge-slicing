"""Re-export the ONNX copies of the FFT-based models (Autoformer, FEDformer) without retraining.

tf2onnx 1.12 left tf.signal.rfft as an "RFFT" node, which onnxruntime cannot load, so every
simulation of mt_autoformer / mt_fedformer on the VM failed at start-up. mtl/blocks.py now
computes the same FFTs as matrix products. This script, for every trained .keras model of
these two backbones:
  1. loads it (same trained weights),
  2. checks that the matrix version gives the same outputs as the original FFT version,
  3. exports a new .onnx (opset 13, plain MatMul) over the old one,
  4. if onnxruntime is installed (it is on the VM, not on Windows), checks the new .onnx against
     the original FFT outputs; otherwise they are checked on the VM after copying.

Run (Anaconda Prompt, in this folder):  python reexport_fft_onnx.py
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")       # CPU is enough, keeps the GPU cool
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

import config as C
from common import custom_layers  # noqa: F401  (registers the custom layers)
from common import utils
from mtl import blocks

TAGS = ["mt_autoformer", "mt_fedformer", "mt_autoformer_st", "mt_fedformer_st"]
TOL = 1e-3


def outputs(model, x):
    y = model(x, training=False)
    if isinstance(y, dict):
        return [np.asarray(y[k]) for k in sorted(y)]
    if isinstance(y, (list, tuple)):
        return [np.asarray(v) for v in y]
    return [np.asarray(y)]


def main():
    try:
        import onnxruntime as ort
    except ImportError:
        ort = None
        print("onnxruntime not installed here: ONNX files are written, the VM checks them\n")
    root = C.ARTIFACTS_DIR / "mtl"
    rng = np.random.default_rng(0)
    n_ok = n_bad = 0
    for tag in TAGS:
        for path in sorted(root.glob(f"{tag}/seed*/model_*.keras")):
            name = f"{tag}/{path.parent.name}/{path.name}"
            try:
                tf.keras.backend.clear_session()
                model = tf.keras.models.load_model(str(path), compile=False)
                shape = tuple(model.input_shape[1:])
                x = rng.normal(size=(64,) + shape).astype("float32")
                blocks.USE_FFT = True
                ref = outputs(model, x)
                blocks.USE_FFT = False
                new = outputs(model, x)
                d_keras = max(float(np.abs(a - b).max()) for a, b in zip(ref, new))

                onnx_path = path.with_suffix(".onnx")
                if not utils.export_onnx(model, shape, onnx_path, opset=13):
                    raise RuntimeError("ONNX export failed (see .onnx_failed.txt)")
                path.with_suffix(".onnx_failed.txt").unlink(missing_ok=True)
                if ort is None:
                    ok = d_keras < TOL
                    n_ok += ok
                    n_bad += not ok
                    print(f"{'OK ' if ok else 'BAD'} {name:55s} max diff keras {d_keras:.1e}  onnx written",
                          flush=True)
                    continue
                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                onx = sess.run(None, {sess.get_inputs()[0].name: x})
                names = [o.name for o in sess.get_outputs()]
                # match ONNX outputs to Keras outputs by shape and closeness
                d_onnx = 0.0
                for r in ref:
                    diffs = [float(np.abs(r - o).max()) for o in onx if np.shape(o) == np.shape(r)]
                    d_onnx = max(d_onnx, min(diffs) if diffs else float("inf"))
                ok = d_keras < TOL and d_onnx < TOL
                n_ok += ok
                n_bad += not ok
                print(f"{'OK ' if ok else 'BAD'} {name:55s} max diff keras {d_keras:.1e}  onnx {d_onnx:.1e}"
                      f"  outputs {names}", flush=True)
            except Exception as e:                     # noqa: BLE001
                n_bad += 1
                print(f"BAD {name}: {type(e).__name__}: {e}", flush=True)
    print(f"\n{n_ok} OK, {n_bad} BAD")


if __name__ == "__main__":
    main()
