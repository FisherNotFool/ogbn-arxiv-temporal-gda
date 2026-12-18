#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GDA_GPU_UUID:-0}"
py="${GDA_PYTHON:-python3}"

exec 8>.all.lock
flock -n 8 || exit 1
trap 'rc=$?; printf "%s pipeline exit=%s\n" "$(date -Is)" "$rc"; exit "$rc"' EXIT
printf 'Full pipeline queued %s\n' "$(date -Is)"
"$py" -c 'import matplotlib'
"$py" test_e0.py
"$py" test_formal.py

# The original E0 download is a single HTTPS stream. Reuse the full, validated
# archive from the parallel HTTPS transfer if it completes first.
started=$(date +%s)
while ! grep -Fq 'E0 complete' e0.log; do
  if [[ -f data/arxiv.zip.accelerated && ! -f data/arxiv.zip ]]; then
    if [[ -f e0.pid ]]; then
      p=$(cat e0.pid)
      if ps -p "$p" -o args= | grep -Fxq 'bash server_e0.sh'; then
        ps -o pid=,args= --ppid "$p" | awk '/curl .*arxiv.zip.part .*snap\.stanford\.edu/ {print $1}' |
          while read -r c; do kill -TERM "$c" 2>/dev/null || true; done
        kill -TERM "$p" 2>/dev/null || true
        sleep 2
      fi
    fi
    # The sidecar validates the exact URL, size and ZIP CRC before publishing.
    ln -- data/arxiv.zip.accelerated data/arxiv.zip
    printf '%s validated parallel download installed\n' "$(date -Is)"
  fi
  if [[ -f e0.pid ]]; then
    p=$(cat e0.pid)
    if ps -p "$p" -o args= | grep -Fxq 'bash server_e0.sh'; then
      [[ $(($(date +%s)-started)) -lt 14400 ]] || { echo 'E0 wait timeout'; exit 1; }
      sleep 30
      continue
    fi
  fi
  if [[ -f data/arxiv.zip ]]; then
    if grep -Fq 'E0 complete' e0.log; then break; fi
    # Preserve the first attempt log and run only missing E0 work.
    cp -p -- e0.log "e0-previous-$(date +%s).log"
    bash server_e0.sh >>e0.log 2>&1
  else
    printf 'E0 stopped without a verified data archive\n'
    exit 1
  fi
done

[[ -f prepared/audit/checks.json && -f prepared/source_labels/A.npz ]]
mkdir -p experiment
cp -- protocol.json runs.csv environment.txt experiment/
printf '%s\n' 'Codex assisted with planning, implementation, server execution and checks. Human verification of the final evidence remains required.' >experiment/ai_usage.md
"$py" formal.py run
"$py" score.py
tar -czf results-with-evidence.tar.gz.tmp --exclude='best.pt' -C "$PWD" experiment
mv -- results-with-evidence.tar.gz.tmp results-with-evidence.tar.gz
sha256sum results-with-evidence.tar.gz >results-with-evidence.sha256
printf 'ALL COMPLETE %s\n' "$(date -Is)"
