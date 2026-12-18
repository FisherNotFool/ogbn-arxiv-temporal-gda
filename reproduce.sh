#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
base=$(mktemp -d "$PWD/work.XXXXXXXX")
echo "New experiment: $base"
export GDA_PYTHON="$(command -v python3)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GDA_GPU_UUID:-0}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
mkdir "$base/initial" "$base/supplement"
cp initial/src/*.{py,sh} initial/experiment/{protocol.json,runs.csv} "$base/initial/"
cp -r supplement/{core,protocol.json,e4.py,e6.py,analyze.py} "$base/supplement/"
(
    cd "$base/initial"
    bash server_e0.sh 2>&1 | tee e0.log
    bash server_all.sh 2>&1 | tee all.log
)
cd "$base/supplement"
"$GDA_PYTHON" e4.py --original "$base/initial"
"$GDA_PYTHON" e6.py --original "$base/initial"
"$GDA_PYTHON" -c 'import sys, analyze; from pathlib import Path; analyze.run(Path(sys.argv[1]))' "$base/initial"
echo "Done: $base"
