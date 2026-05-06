#!/usr/bin/env python3
"""Evaluate semantic segmentation from predicted class-id masks."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate semseg masks with per-class ACC/IoU.")
    parser.add_argument("--pred-dir", required=True, type=str, help="Predicted class-id mask directory (mask2).")
    parser.add_argument("--gt-dir", required=True, type=str, help="Ground-truth semantic mask directory.")
    parser.add_argument(
        "--categories-json",
        required=True,
        type=str,
        help="Panoptic categories json used for id->name mapping.",
    )
    parser.add_argument("--output-dir", required=True, type=str, help="Directory to save reports.")
    parser.add_argument("--ignore-index", default=255, type=int, help="Ignore label in GT.")
    parser.add_argument(
        "--progress-interval",
        default=50,
        type=int,
        help="Print progress every N GT files.",
    )
    parser.add_argument(
        "--include-gt-background",
        action="store_true",
        help="If set, include GT background (class id 0) in evaluation. "
        "Default behavior excludes GT background and evaluates only GT non-background pixels.",
    )
    return parser.parse_args()


def load_categories(categories_json: str) -> Tuple[List[int], Dict[int, str]]:
    with open(categories_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    categories = data.get("categories", [])
    if not categories:
        raise ValueError(f"No categories found in: {categories_json}")
    ids = sorted({int(c["id"]) for c in categories})
    id_to_name = {int(c["id"]): str(c["name"]) for c in categories}
    return ids, id_to_name


def read_mask(path: Path) -> np.ndarray:
    return np.array(Image.open(path), dtype=np.int64)


def find_pred_path(pred_dir: Path, stem: str) -> Path | None:
    png = pred_dir / f"{stem}.png"
    tif = pred_dir / f"{stem}.tif"
    tiff = pred_dir / f"{stem}.tiff"
    for p in (png, tif, tiff):
        if p.exists():
            return p
    return None


def build_confusion(
    gt_dir: Path,
    pred_dir: Path,
    class_ids: List[int],
    ignore_index: int,
    include_gt_background: bool,
    progress_interval: int,
) -> Tuple[np.ndarray, int, int, List[str], int, int]:
    id_to_idx = {cid: i for i, cid in enumerate(class_ids)}
    n_cls = len(class_ids)
    conf = np.zeros((n_cls, n_cls), dtype=np.int64)

    gt_files = sorted([p for p in gt_dir.iterdir() if p.suffix.lower() in {".png", ".tif", ".tiff"}])
    if not gt_files:
        raise ValueError(f"No gt masks found in: {gt_dir}")
    total_files = len(gt_files)
    start_time = time.time()

    print(f"Total GT files to scan: {total_files}", flush=True)

    used_images = 0
    skipped_images = 0
    skipped_names: List[str] = []
    evaluated_pixels = 0
    ignored_bg_pixels = 0

    for i, gt_path in enumerate(gt_files, start=1):
        pred_path = find_pred_path(pred_dir, gt_path.stem)
        if pred_path is None:
            skipped_images += 1
            skipped_names.append(gt_path.name)
            if progress_interval > 0 and (i % progress_interval == 0 or i == total_files):
                elapsed = time.time() - start_time
                speed = i / elapsed if elapsed > 0 else 0.0
                eta = (total_files - i) / speed if speed > 0 else 0.0
                print(
                    f"[{i}/{total_files}] {i / total_files * 100:.1f}% | used={used_images} skipped={skipped_images} "
                    f"| elapsed={elapsed:.1f}s eta={eta:.1f}s",
                    flush=True,
                )
            continue

        gt = read_mask(gt_path)
        pred = read_mask(pred_path)
        if gt.shape != pred.shape:
            raise ValueError(f"Shape mismatch for {gt_path.name}: gt={gt.shape}, pred={pred.shape}")

        valid = gt != ignore_index
        if not include_gt_background:
            bg_mask = gt == 0
            ignored_bg_pixels += int((bg_mask & valid).sum())
            valid = valid & (~bg_mask)
        if not np.any(valid):
            if progress_interval > 0 and (i % progress_interval == 0 or i == total_files):
                elapsed = time.time() - start_time
                speed = i / elapsed if elapsed > 0 else 0.0
                eta = (total_files - i) / speed if speed > 0 else 0.0
                print(
                    f"[{i}/{total_files}] {i / total_files * 100:.1f}% | used={used_images} skipped={skipped_images} "
                    f"| elapsed={elapsed:.1f}s eta={eta:.1f}s",
                    flush=True,
                )
            continue

        gt_v = gt[valid]
        pred_v = pred[valid]
        evaluated_pixels += int(gt_v.size)

        # Unknown labels are ignored to keep evaluation closed-set on category ids.
        mapped = np.full(gt_v.shape, -1, dtype=np.int64)
        pred_mapped = np.full(pred_v.shape, -1, dtype=np.int64)
        for cid, idx in id_to_idx.items():
            mapped[gt_v == cid] = idx
            pred_mapped[pred_v == cid] = idx

        keep = (mapped >= 0) & (pred_mapped >= 0)
        if np.any(keep):
            hist = np.bincount(
                n_cls * mapped[keep].astype(np.int64) + pred_mapped[keep].astype(np.int64),
                minlength=n_cls * n_cls,
            ).reshape(n_cls, n_cls)
            conf += hist
        used_images += 1
        if progress_interval > 0 and (i % progress_interval == 0 or i == total_files):
            elapsed = time.time() - start_time
            speed = i / elapsed if elapsed > 0 else 0.0
            eta = (total_files - i) / speed if speed > 0 else 0.0
            print(
                f"[{i}/{total_files}] {i / total_files * 100:.1f}% | used={used_images} skipped={skipped_images} "
                f"| elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    return conf, used_images, skipped_images, skipped_names, evaluated_pixels, ignored_bg_pixels


def compute_metrics(conf: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    conf = conf.astype(np.float64)
    tp = np.diag(conf)
    gt_pixels = conf.sum(axis=1)
    pred_pixels = conf.sum(axis=0)
    union = gt_pixels + pred_pixels - tp

    class_acc = np.divide(tp, gt_pixels, out=np.zeros_like(tp), where=gt_pixels > 0)
    class_iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)

    mean_acc = float(np.mean(class_acc))
    mean_iou = float(np.mean(class_iou))
    return class_acc, class_iou, mean_acc, mean_iou


def main() -> None:
    args = parse_args()
    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    class_ids, id_to_name = load_categories(args.categories_json)
    conf, used_images, skipped_images, skipped_names, evaluated_pixels, ignored_bg_pixels = build_confusion(
        gt_dir=gt_dir,
        pred_dir=pred_dir,
        class_ids=class_ids,
        ignore_index=args.ignore_index,
        include_gt_background=args.include_gt_background,
        progress_interval=args.progress_interval,
    )
    class_acc, class_iou, mean_acc, mean_iou = compute_metrics(conf)

    rows = []
    for i, cid in enumerate(class_ids):
        rows.append(
            {
                "class_id": cid,
                "class_name": id_to_name.get(cid, f"class_{cid}"),
                "acc": float(class_acc[i]),
                "iou": float(class_iou[i]),
            }
        )

    csv_path = out_dir / "per_class_metrics.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class_id", "class_name", "acc", "iou"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "used_images": used_images,
        "skipped_images": skipped_images,
        "mean_acc": mean_acc,
        "mean_iou": mean_iou,
        "ignore_index": args.ignore_index,
        "include_gt_background": args.include_gt_background,
        "evaluated_pixels": evaluated_pixels,
        "ignored_gt_background_pixels": ignored_bg_pixels,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(out_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"used_images={used_images}\n")
        f.write(f"skipped_images={skipped_images}\n")
        f.write(f"mean_acc={mean_acc:.6f}\n")
        f.write(f"mean_iou={mean_iou:.6f}\n")
        f.write(f"include_gt_background={args.include_gt_background}\n")
        f.write(f"evaluated_pixels={evaluated_pixels}\n")
        f.write(f"ignored_gt_background_pixels={ignored_bg_pixels}\n")
        if skipped_names:
            f.write("skipped_examples=" + ",".join(skipped_names[:20]) + "\n")

    print("===== Semantic Segmentation Evaluation =====")
    print(f"pred_dir: {pred_dir}")
    print(f"gt_dir:   {gt_dir}")
    print(f"used_images: {used_images}, skipped_images: {skipped_images}")
    print(f"include_gt_background: {args.include_gt_background}")
    print(f"evaluated_pixels: {evaluated_pixels}, ignored_gt_background_pixels: {ignored_bg_pixels}")
    print(f"mACC: {mean_acc * 100:.2f}%")
    print(f"mIoU: {mean_iou * 100:.2f}%")
    print(f"Per-class CSV: {csv_path}")
    print("")
    print("class_id,class_name,acc(%),iou(%)")
    for r in rows:
        print(f"{r['class_id']},{r['class_name']},{r['acc'] * 100:.2f},{r['iou'] * 100:.2f}")


if __name__ == "__main__":
    main()
