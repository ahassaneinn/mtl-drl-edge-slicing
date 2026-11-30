# simulation/: ns-3 scenarios, DRL agents and evaluation (Stage 2)

Runs on Ubuntu. Needs the dataset and the outputs of `../training` (`split/` and `mtl/`).

## 1. One-time setup (about 30-60 min, mostly the ns-3 + 5G-LENA build)
```
cd <repo>/simulation
bash setup_vm.sh --artifacts <path to training outputs> --dataset <path to CombinedALLSerGeoFixedGRTTSrcLoad.csv>
```
`<path to training outputs>` is the folder that holds `split/` and `mtl/` (by default
`%USERPROFILE%\edge_slice_runs\outputs` on the training machine; copy it over first).

The script creates a separate tree `~/ns-3-edge-slice` (ns-3.48 + 5G-LENA v5.1, optimized build), copies
`ns-3/orchestrator.cc` to its `scratch/` and this folder's `python/` to `~/ns-3-edge-slice/edge_slice/`, and
creates the virtual environment `~/edge-slice-venv`. Change the locations with `NS3_DIR=...` and
`VENV=...`. If bash reports `$'\r': command not found` (file checked out with Windows line
endings), run `sed -i 's/\r$//' setup_vm.sh` first.

## 2. Run
```
source ~/edge-slice-venv/bin/activate
cd ~/ns-3-edge-slice/edge_slice
python3 run_linux.py check                      # everything in place?
python3 run_linux.py prep                       # replay files from the test split
python3 run_linux.py smoke                      # quick end-to-end test, one line per run
python3 run_linux.py run --plan core --jobs 4   # full evaluation plan
python3 run_linux.py evaluate                   # outputs/results/
python3 -m evaluation.constraint_report --results outputs/results --out outputs/results
```
When the code changes, re-run `setup_vm.sh` (without the options if the artifacts and dataset are
already in place): it keeps the clones, refreshes the code and rebuilds.

See `python/README.md` for the methods, scenarios and outputs, and `ns-3/PROTOCOL.md` for the
network models and the agent-simulator protocol.
