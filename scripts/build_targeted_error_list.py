#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build targeted worst-case sample list per class.")
    p.add_argument(
        "--pred-dir",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/output_mix_val_2_1_closedset/pred_data/panoptic_genseg_pano_predict/mask2",
    )
    p.add_argument("--gt-dir", default="/mnt_llm_A100/rs-segment-datasets/mix_val/mix_val_2.1/ann_dir/val")
    p.add_argument("--img-dir", default="/mnt_llm_A100/rs-segment-datasets/mix_val/mix_val_2.1/img_dir/val")
    p.add_argument(
        "--categories-json",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/assets/pano/annotations_val.json",
    )
    p.add_argument(
        "--target-class-ids",
        type=int,
        nargs="+",
        default=[42, 28, 10, 23, 12, 17],
        help="Default: parking_lot,aquaculture,airport,stadium,railway_station,greenhouse",
    )
    p.add_argument("--topk-per-class", type=int, default=20)
    p.add_argument("--ignore-index", type=int, default=255)
    p.add_argument(
        "--output-csv",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/output_mix_val_2_1_closedset/eval_semseg_no_bg/targeted_error_samples_top20.csv",
    )
    return p.parse_args()


def read_mask(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path), dtype=np.int64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def find_pred(pred_dir: Path, stem: str) -> Path | None:
    for ext in (".png", ".tif", ".tiff"):
        p = pred_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def main() -> None:
    args = parse_args()
    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    img_dir = Path(args.img_dir)
    out_csv = Path(args.output_csv)

    with open(args.categories_json, "r", encoding="utf-8") as f:
        cats = json.load(f)["categories"]
    id2name = {int(c["id"]): str(c["name"]) for c in cats}

    stats_by_cls: dict[int, list[dict]] = {cid: [] for cid in args.target_class_ids}

    gt_files = sorted([p for p in gt_dir.iterdir() if p.suffix.lower() in {".png", ".tif", ".tiff"}])
    for gt_path in gt_files:
        pred_path = find_pred(pred_dir, gt_path.stem)
        if pred_path is None:
            continue
        gt = read_mask(gt_path)
        pred = read_mask(pred_path)
        if gt.shape != pred.shape:
            continue

        valid = gt != args.ignore_index
        gt = gt[valid]
        pred = pred[valid]
        if gt.size == 0:
            continue

        for cid in args.target_class_ids:
            cls_mask = gt == cid
            gt_pixels = int(cls_mask.sum())
            if gt_pixels == 0:
                continue
            tp = int(((pred == cid) & cls_mask).sum())
            fn = gt_pixels - tp
            fn_ratio = fn / gt_pixels
            # Predicted as background among GT==cid
            pred_bg = int(((pred == 0) & cls_mask).sum())
            pred_bg_ratio = pred_bg / gt_pixels

            stats_by_cls[cid].append(
                {
                    "sample_id": gt_path.stem,
                    "class_id": cid,
                    "class_name": id2name.get(cid, f"class_{cid}"),
                    "gt_pixels": gt_pixels,
                    "tp_pixels": tp,
                    "fn_pixels": fn,
                    "fn_ratio": fn_ratio,
                    "pred_bg_pixels": pred_bg,
                    "pred_bg_ratio": pred_bg_ratio,
                    "img_path": str(img_dir / f"{gt_path.stem}.tif"),
                    "gt_path": str(gt_path),
                    "pred_path": str(pred_path),
                }
            )

    rows: list[dict] = []
    for cid in args.target_class_ids:
        arr = stats_by_cls.get(cid, [])
        # Worst first: high fn_ratio, then larger gt_pixels
        arr.sort(key=lambda x: (x["fn_ratio"], x["gt_pixels"]), reverse=True)
        rows.extend(arr[: args.topk_per_class])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "class_name",
                "sample_id",
                "gt_pixels",
                "tp_pixels",
                "fn_pixels",
                "fn_ratio",
                "pred_bg_pixels",
                "pred_bg_ratio",
                "img_path",
                "gt_path",
                "pred_path",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved targeted list: {out_csv}")
    for cid in args.target_class_ids:
        count = sum(1 for r in rows if int(r["class_id"]) == cid)
        print(f"class {cid} ({id2name.get(cid, 'unknown')}): {count} samples")


if __name__ == "__main__":
    main()
