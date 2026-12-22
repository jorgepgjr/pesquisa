#!/usr/bin/env bash
set -euo pipefail

STATUS_JSON="/mnt/ivisionlab_jorge/jorge_pesquisa/datasets/tcga_rcc/status.json"
LOG="/mnt/ivisionlab_jorge/jorge_pesquisa/logs/baseline_tcga_rcc.log"
mkdir -p "$(dirname "$LOG")"

read_status() {
  python3 - "$STATUS_JSON" << 'PYEOF'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    print("missing|0|0")
else:
    d = json.loads(p.read_text(encoding="utf-8"))
    state = d.get("state", "unknown")
    done = d.get("files_done", 0)
    total = d.get("files_total", 0)
    print(f"{state}|{done}|{total}")
PYEOF
}

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [WATCHER] Waiting for TCGA-RCC download to complete ($STATUS_JSON)..." | tee -a "$LOG"
ITER=0
while true; do
  INFO=$(read_status 2>/dev/null || echo "read_err|0|0")
  STATE="${INFO%%|*}"
  if [[ "$STATE" == completed* ]]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [WATCHER] TCGA-RCC download finished ($INFO)! Launching Baseline pipeline in 15s..." | tee -a "$LOG"
    sleep 15
    exec /home/jorge/workspace/pesquisa/experimento_slic_mil/run_baseline_tcga_rcc_freya.sh
  fi
  if (( ITER % 15 == 0 )); then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] [WATCHER] Still waiting for TCGA-RCC download ($INFO)..." | tee -a "$LOG"
  fi
  ITER=$((ITER + 1))
  sleep 60
done
