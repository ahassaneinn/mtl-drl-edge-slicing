# Edge-network orchestration: forecasting-assisted joint edge-server and slice selection

A two-stage framework for joint edge-server and network-slice selection. Stage 1 trains
multitask forecasters offline on 5G gaming and video-streaming traces. Stage 2 runs every
orchestration method in closed loop with ns-3. In ns-3, each method picks an edge server and a
network slice for each flow, and every method is evaluated on the same test traffic.

| Role | Stage 1: multitask forecasting | Stage 2: closed-loop orchestration |
|---|---|---|
| Proposed framework | MT-EUA with 7 backbones (DNN, LSTM, GRU, Transformer, Autoformer-style, FEDformer, TFT) + single-task ablation | Pure-JDDQN, MTL-JDDQN |
| Proposed, new | **SDF-MTL**: slice-aware, decision-focused, conformally calibrated forecaster | **CR-BDDQN**: constrained (Lagrangian), factorised dueling DDQN with a conformal shield, + 2 ablations |
| Literature baselines | LSTTN, STFT, TFT (single-task) | UCB, DSAM, CMMA-DDQN |
| References | Persistence | Nearest, least-loaded and random heuristics; static allocation; oracle |

## Repository layout
```
training/      Stage 1: data split, Bayesian optimisation, 5-seed training, ONNX export   (Windows or any OS)
simulation/    Stage 2: ns-3 scenario (orchestrator.cc), DRL agents, run plan, evaluation   (Ubuntu)
data/          put the dataset here (not included)
```
`config.py` is the same file in `training/` and `simulation/python/`. It holds the single
definition of the split, features, slice catalogue, prices, SLA targets, seeds and run budget.
If you change a setting, change it in both copies.

## Dataset
We use the **GAViST5G** dataset (5G gaming and video-streaming traffic). The aggregated
version is on Kaggle:
https://www.kaggle.com/datasets/ahassanein/aggregated-gaming-and-video-streaming-traffic-for-5g

The code expects the file `CombinedALLSerGeoFixedGRTTSrcLoad.csv`. Put it in `data/`, or set the
`EDGE_SLICE_DATASET` environment variable to its path. The services used are Netflix, YouTube and
Prime Video (video) and Valorant, League of Legends and Teamfight Tactics (gaming).

## Replicating the results
**1. Stage 1: offline training** (`training/`, GPU recommended)
```
conda create -n edge-slice python=3.10 -y && conda activate edge-slice
conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0 -y     # GPU on native Windows only
pip install -r training/requirements-gpu.txt                       # or requirements-cpu.txt
cd training
python run_windows.py check          # versions, GPU, dataset path
python run_windows.py all --smoke    # end-to-end crash test on a small subset
python run_windows.py all            # split, BO (40 trials), 5-seed training, ablation, summary
```
The script is resumable: run the same command again after an interruption. Outputs go to
`%USERPROFILE%\edge_slice_runs\outputs` (override with `EDGE_SLICE_OUTPUT_DIR`). See `training/README.md`.
For models that use an FFT (Autoformer-style, FEDformer), `reexport_fft_onnx.py` re-exports the
ONNX files with a matrix DFT so that they run in onnxruntime.

**2. Stage 2: ns-3 simulations** (`simulation/`, Ubuntu)

Copy the training outputs (`split/` and `mtl/`) and the dataset to the Linux machine. Then:
```
cd simulation
bash setup_vm.sh --artifacts <training outputs> --dataset <path to the CSV>   # ns-3.48 + 5G-LENA v5.1
source ~/edge-slice-venv/bin/activate && cd ~/ns-3-edge-slice/edge_slice
python3 run_linux.py check && python3 run_linux.py prep && python3 run_linux.py smoke
python3 run_linux.py run --plan core --jobs 4
python3 run_linux.py evaluate
python3 -m evaluation.constraint_report --results outputs/results --out outputs/results
```
`--plan core` is the full evaluation plan. It runs every method on the main test with 5 seeds,
and the core methods on the edge-UPF, dynamic, ×2 and ×4 user-scale and 5G-LENA scenarios with
3 seeds. That is a few hundred ns-3 runs, and the DRL agents train for 20 episodes each, so
expect several days on one machine. Run budgets are set in `config.py` (`TRAIN_EPISODES`,
`TRAIN_WINDOW_HOURS`, `NR_SEEDS`, ...). See `simulation/README.md`,
`simulation/python/README.md` and `simulation/ns-3/PROTOCOL.md`.

**Results.** `outputs/results/` holds per-scenario summaries (mean and 95% CI over seeds, three
pricing scenarios), simulated vs measured RTT validation, training curves and the constraint
table (SLA targets: video ≤ 5%, gaming ≤ 2% of flows violated).

## Requirements
- Stage 1: Python 3.10 + TensorFlow 2.10.1 (native-Windows GPU), or Python 3.10–3.12 +
  TensorFlow 2.15–2.16 (CPU), Optuna, tf2onnx, onnxruntime. See `training/requirements-*.txt`.
- Stage 2: Ubuntu with g++, CMake and Ninja; ns-3.48 and 5G-LENA v5.1 (installed by
  `setup_vm.sh`); Python packages in `simulation/python/requirements-linux.txt`.

## License
Apache License 2.0, see [LICENSE](LICENSE). The dataset has its own license; see its Kaggle page.
