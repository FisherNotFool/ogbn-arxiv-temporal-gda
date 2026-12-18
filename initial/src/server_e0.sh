#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Set GDA_GPU_UUID to choose a GPU (default: index 0).
export CUDA_VISIBLE_DEVICES="${GDA_GPU_UUID:-0}"
py="${GDA_PYTHON:-python3}"
archive=data/arxiv.zip
part="$archive.part"
url=https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip

exec 9>.e0.lock
flock -n 9 || { printf '%s\n' 'E0 already running'; exit 1; }
printf 'E0 started %s\n' "$(date -Is)"
mkdir -p data
if [[ ! -e environment.txt ]]; then
  {
    date -Is
    uname -smr
    nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
    "$py" -m pip freeze
  } >environment.txt
fi
"$py" test_e0.py

if [[ ! -f "$archive" ]]; then
  attempts=0
  while [[ ! -f "$part" || "$(stat -c%s "$part")" -lt 83058288 ]]; do
    attempts=$((attempts + 1))
    [[ "$attempts" -le 16 ]] || { echo 'Download retry limit reached'; exit 1; }
    printf 'Downloading %s, offset %s\n' "$(date -Is)" "$(stat -c%s "$part" 2>/dev/null || echo 0)"
    if curl --fail --silent --show-error --location --continue-at - --connect-timeout 15 \
       --speed-time 120 --speed-limit 1024 --max-time 1800 -o "$part" "$url"; then
      break
    fi
    sleep 15
  done
  [[ "$(stat -c%s "$part")" == 83058288 ]]
  "$py" -m zipfile -t "$part"
  mv -- "$part" "$archive"
fi
sha256sum "$archive"
if [[ ! -f prepared/audit/checks.json ]]; then
  "$py" audit.py "$archive" protocol.json prepared
fi
cat prepared/audit/domains.csv
"$py" -c 'import json; r=json.load(open("prepared/audit/checks.json")); assert not r["high_isolation"], "High isolation: inspect the report before continuing"'
if [[ ! -f prepared/source_labels/A.npz ]]; then
  "$py" train.py source-labels A "$archive"
fi
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')
if [[ "$free" -lt 12000 ]]; then
  printf 'Stopping before smoke: GPU free MiB = %s\n' "$free"
  exit 1
fi
for id in A_mlp_full_s42 A_gcn_full_s42 A_sage_full_s42 AC_sage_mmd_full_s42 AC_sage_dann_full_s42; do
  if [[ -d "smoke/$id" ]]; then
    "$py" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="ok"' "smoke/$id/status.json"
  else
    "$py" train.py smoke "$id"
  fi
done
printf 'E0 complete %s; no target scores were calculated.\n' "$(date -Is)"
