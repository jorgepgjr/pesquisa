#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="/mnt/ivisionlab_jorge/jorge_pesquisa/hf_cache"
export TORCH_HOME="/mnt/ivisionlab_jorge/jorge_pesquisa/torch_cache"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

cd /home/jorge/workspace/pesquisa/experimento_slic_mil

LOG="/mnt/ivisionlab_jorge/jorge_pesquisa/logs/baseline_tcga_rcc.log"
DATASET_DIR="/mnt/ivisionlab_jorge/jorge_pesquisa/datasets/tcga_rcc"
FEAT_DIR="/mnt/ivisionlab_jorge/jorge_pesquisa/features/tcga_rcc"
BENCH_DIR="/mnt/ivisionlab_jorge/jorge_pesquisa/benchmarks/tcga_rcc"
mkdir -p "$(dirname "$LOG")" "$FEAT_DIR" "$BENCH_DIR"

{
  echo "============================================================"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STAGE 0: Verifying downloaded TCGA-RCC slides & cleaning /tmp/gdc_stage/tcga_rcc"
  echo "============================================================"
  rm -rf /tmp/gdc_stage/tcga_rcc 2>/dev/null || true
  df -h / | tail -n 1

  MANIFEST_TO_USE="$DATASET_DIR/manifest.csv"
  MISSING_COUNT=$(.venv/bin/python - "$DATASET_DIR" "$FEAT_DIR" << 'PYEOF'
import pathlib, sys
import pandas as pd

dataset_dir = pathlib.Path(sys.argv[1])
feat_dir = pathlib.Path(sys.argv[2])
df = pd.read_csv(dataset_dir / "manifest.csv")
raw = dataset_dir / "raw_wsi"
avail = df[df["filename"].apply(lambda f: (raw / str(f)).is_file())]
missing = len(df) - len(avail)
if missing > 0:
    avail.to_csv(feat_dir / "manifest_available.csv", index=False)
print(missing)
PYEOF
)
  if [ "$MISSING_COUNT" -gt 0 ]; then
    echo "[WARN] $MISSING_COUNT slides missing from raw_wsi; using filtered $FEAT_DIR/manifest_available.csv"
    MANIFEST_TO_USE="$FEAT_DIR/manifest_available.csv"
  else
    echo "[OK] All slides in manifest.csv are present on disk!"
  fi

  echo "============================================================"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STAGE 1: Extracting TCGA-RCC BASELINE (Grid 224x224) x 3 FMs (UNI, UNI2-h, Virchow2)"
  echo "============================================================"

  .venv/bin/python extract_multifm_cohort.py \
    --cohort tcga_rcc \
    --manifest "$MANIFEST_TO_USE" \
    --raw-dir "$DATASET_DIR/raw_wsi" \
    --out-dir "$FEAT_DIR" \
    --methods grid \
    --fms uni uni2_h virchow2 \
    --stage-dir /tmp/wsi_extract_stage

  echo "============================================================"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STAGE 2: Training & Evaluating 10-Fold MIL Benchmark (5 Families x 3 FMs)"
  echo "============================================================"

  .venv/bin/python train_eval_multifm_mil.py \
    --cohort tcga_rcc \
    --manifest "$MANIFEST_TO_USE" \
    --features-root "$FEAT_DIR" \
    --out-dir "$BENCH_DIR" \
    --methods grid \
    --fms uni uni2_h virchow2 \
    --models abmil clam_sb dtfd transmil mambamil \
    --n-folds 10 \
    --epochs 30 \
    --patience 8 \
    --min-epochs 10

  echo "============================================================"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] TCGA-RCC BASELINE PIPELINE FINISHED!"
  echo "============================================================"
} 2>&1 | tee -a "$LOG"
