#!/bin/bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$ROOT_DIR/xsam:${PYTHONPATH:-}"

CONFIG="${CONFIG:-$ROOT_DIR/xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_fineture_base/xsam_base_mixed_finetune_all.py}"
CKPT="${CKPT:-/mnt_llm_A100_V1/shui/LAE/OneTerra-train/wkdrs/s3_mixed_fineture_base/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune_all_v1/pytorch_model.bin}"
IMG_DIR="${IMG_DIR:-/mnt_llm_A100/rs-segment-datasets/mix_val/mix_val_2.1/img_dir/val}"
GT_DIR="${GT_DIR:-/mnt_llm_A100/rs-segment-datasets/mix_val/mix_val_2.1/ann_dir/val}"
CAT_JSON="${CAT_JSON:-$ROOT_DIR/assets/pano/annotations_val.json}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/output_mix_val_2_1_closedset}"
MAX_IMAGES="${MAX_IMAGES:--1}"
IGNORE_INDEX="${IGNORE_INDEX:-255}"

PRED_ROOT="$OUT_DIR/pred_data/panoptic_genseg_pano_predict"
MASK2_DIR="$PRED_ROOT/mask2"
EVAL_OUT="$OUT_DIR/eval_semseg"

echo "===== Stage 1: Closed-set Panoptic Prediction (genseg) ====="
echo "CONFIG:    $CONFIG"
echo "CKPT:      $CKPT"
echo "IMG_DIR:   $IMG_DIR"
echo "OUT_DIR:   $OUT_DIR"
echo "CAT_JSON:  $CAT_JSON"
echo "MAX_IMAGES:$MAX_IMAGES"

cd "$ROOT_DIR"
python xsam/xsam/tools/predict_genseg_pano.py \
  "$CONFIG" \
  --pth_model "$CKPT" \
  --image-dir "$IMG_DIR" \
  --output-dir "$OUT_DIR" \
  --pano-categories-json "$CAT_JSON" \
  --max-images "$MAX_IMAGES"

echo ""
echo "===== Stage 2: Semantic Evaluation from mask2 ====="
python xsam/xsam/tools/eval_semseg_from_mask2.py \
  --pred-dir "$MASK2_DIR" \
  --gt-dir "$GT_DIR" \
  --categories-json "$CAT_JSON" \
  --output-dir "$EVAL_OUT" \
  --ignore-index "$IGNORE_INDEX"

echo ""
echo "Done. Key files:"
echo "  - Semantic masks: $MASK2_DIR"
echo "  - Per-class CSV:  $EVAL_OUT/per_class_metrics.csv"
echo "  - Summary JSON:   $EVAL_OUT/summary.json"
