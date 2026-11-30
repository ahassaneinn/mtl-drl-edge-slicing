#!/usr/bin/env bash
# One-time setup of the simulation environment (Ubuntu).
#
#   bash setup_vm.sh --artifacts /path/to/edge_slice_runs/outputs --dataset /path/to/CombinedALLSerGeoFixedGRTTSrcLoad.csv
#
# Creates a separate, pinned ns-3 tree:
#   $NS3_DIR (default ~/ns-3-edge-slice) = ns-3.48 + 5G-LENA nr v5.1 in contrib/nr, optimized build
#   $NS3_DIR/scratch/orchestrator.cc            the scenario
#   $NS3_DIR/scratch/CombinedALL...csv           the dataset (config.DATASET_CSV)
#   $NS3_DIR/edge_slice/                              the Linux Python code (run_linux.py, agents, evaluation)
#   $NS3_DIR/edge_slice/artifacts/{split,mtl}          copied from the Windows outputs (--artifacts)
#   ~/edge-slice-venv                                 Python virtual environment
# Re-running the script is safe: existing clones are kept, code files are refreshed.
# Override versions with NS3_TAG=... NR_BRANCH=... (they must be a compatible pair, see the
# 5G-LENA README).
set -euo pipefail

NS3_TAG=${NS3_TAG:-ns-3.48}
NR_BRANCH=${NR_BRANCH:-5g-lena-v5.1.y}
NS3_DIR=${NS3_DIR:-$HOME/ns-3-edge-slice}
VENV=${VENV:-$HOME/edge-slice-venv}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ARTIFACTS=""
DATASET=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifacts) ARTIFACTS="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done

echo "== system packages"
sudo apt-get update -y
sudo apt-get install -y g++ cmake ninja-build git python3 python3-venv python3-dev \
  libeigen3-dev libsqlite3-dev pkg-config rsync

echo "== ns-3 ($NS3_TAG) and 5G-LENA ($NR_BRANCH) in $NS3_DIR"
if [[ ! -d "$NS3_DIR" ]]; then
  git clone --depth 1 --branch "$NS3_TAG" https://gitlab.com/nsnam/ns-3-dev.git "$NS3_DIR"
fi
if [[ ! -d "$NS3_DIR/contrib/nr" ]]; then
  git clone --depth 1 --branch "$NR_BRANCH" https://gitlab.com/cttc-lena/nr.git "$NS3_DIR/contrib/nr"
fi

echo "== scenario + Python code"
cp "$HERE/ns-3/orchestrator.cc" "$NS3_DIR/scratch/"
mkdir -p "$NS3_DIR/edge_slice"
rsync -a --exclude artifacts --exclude outputs --exclude __pycache__ "$HERE/python/" "$NS3_DIR/edge_slice/"
if [[ -n "$ARTIFACTS" ]]; then
  echo "== Windows artifacts from $ARTIFACTS"
  mkdir -p "$NS3_DIR/edge_slice/artifacts"
  rsync -a "$ARTIFACTS/split" "$NS3_DIR/edge_slice/artifacts/"
  rsync -a --exclude 'bo' "$ARTIFACTS/mtl" "$NS3_DIR/edge_slice/artifacts/"
fi
if [[ -n "$DATASET" ]]; then
  cp "$DATASET" "$NS3_DIR/scratch/"
fi

echo "== build (optimized; the first build takes a while)"
cd "$NS3_DIR"
./ns3 configure -d optimized --disable-examples --disable-tests
./ns3 build

echo "== Python environment ($VENV)"
python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r "$NS3_DIR/edge_slice/requirements-linux.txt"

cat <<EOF

Setup finished. Next:
  source $VENV/bin/activate
  cd $NS3_DIR/edge_slice
  python3 run_linux.py check
  python3 run_linux.py prep
  python3 run_linux.py smoke
EOF
