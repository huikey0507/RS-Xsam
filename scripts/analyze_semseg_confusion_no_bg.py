#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze per-class confusion (exclude GT background by default).")
    parser.add_argument(
        "--pred-dir",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/output_mix_val_2_1_closedset/pred_data/panoptic_genseg_pano_predict/mask2",
    )
    parser.add_argument("--gt-dir", default="/mnt_llm_A100/rs-segment-datasets/mix_val/mix_val_2.1/ann_dir/val")
    parser.add_argument(
        "--categories-json",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/assets/pano/annotations_val.json",
    )
    parser.add_argument(
        "--metrics-csv",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/output_mix_val_2_1_closedset/eval_semseg_no_bg/per_class_metrics.csv",
    )
    parser.add_argument(
        "--output-csv",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/output_mix_val_2_1_closedset/eval_semseg_no_bg/confusion_top3.csv",
    )
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument("--include-gt-background", action="store_true")
    parser.add_argument("--topk", type=int, default=3)
    return parser.parse_args()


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
    categories_json = Path(args.categories_json)
    metrics_csv = Path(args.metrics_csv)
    out_csv = Path(args.output_csv)

    with categories_json.open("r", encoding="utf-8") as f:
        cats = json.load(f)["categories"]
    class_ids = sorted({int(c["id"]) for c in cats})
    id2name = {int(c["id"]): str(c["name"]) for c in cats}
    id2idx = {cid: i for i, cid in enumerate(class_ids)}
    n_cls = len(class_ids)

    conf = np.zeros((n_cls, n_cls), dtype=np.int64)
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
        if not args.include_gt_background:
            valid = valid & (gt != 0)
        if not np.any(valid):
            continue
        gt_v = gt[valid]
        pred_v = pred[valid]

        g = np.full(gt_v.shape, -1, dtype=np.int64)
        p = np.full(pred_v.shape, -1, dtype=np.int64)
        for cid, idx in id2idx.items():
            g[gt_v == cid] = idx
            p[pred_v == cid] = idx
        keep = (g >= 0) & (p >= 0)
        if np.any(keep):
            hist = np.bincount(
                n_cls * g[keep].astype(np.int64) + p[keep].astype(np.int64),
                minlength=n_cls * n_cls,
            ).reshape(n_cls, n_cls)
            conf += hist

    # read metrics to attach acc/iou and focus on weak classes
    per_cls = {}
    with metrics_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = int(r["class_id"])
            per_cls[cid] = {
                "acc": float(r["acc"]),
                "iou": float(r["iou"]),
            }

    rows = []
    for cid in class_ids:
        if cid == 0 and not args.include_gt_background:
            continue
        i = id2idx[cid]
        row = conf[i].copy()
        gt_pixels = int(row.sum())
        tp = int(row[i])
        fn = gt_pixels - tp
        row[i] = 0
        top_idx = np.argsort(-row)[: args.topk]
        top_items = []
        for j in top_idx:
            cnt = int(row[j])
            if cnt <= 0:
                continue
            pred_cid = class_ids[j]
            ratio = cnt / gt_pixels if gt_pixels > 0 else 0.0
            top_items.append((pred_cid, id2name.get(pred_cid, str(pred_cid)), cnt, ratio))

        item = {
            "class_id": cid,
            "class_name": id2name.get(cid, f"class_{cid}"),
            "acc": per_cls.get(cid, {}).get("acc", 0.0),
            "iou": per_cls.get(cid, {}).get("iou", 0.0),
            "gt_pixels": gt_pixels,
            "tp_pixels": tp,
            "fn_pixels": fn,
        }
        for k in range(args.topk):
            if k < len(top_items):
                pid, pname, cnt, ratio = top_items[k]
                item[f"top{k+1}_pred_id"] = pid
                item[f"top{k+1}_pred_name"] = pname
                item[f"top{k+1}_count"] = cnt
                item[f"top{k+1}_ratio"] = ratio
            else:
                item[f"top{k+1}_pred_id"] = ""
                item[f"top{k+1}_pred_name"] = ""
                item[f"top{k+1}_count"] = 0
                item[f"top{k+1}_ratio"] = 0.0
        rows.append(item)

    rows.sort(key=lambda x: x["iou"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "class_id",
        "class_name",
        "acc",
        "iou",
        "gt_pixels",
        "tp_pixels",
        "fn_pixels",
    ]
    for k in range(args.topk):
        fieldnames.extend(
            [f"top{k+1}_pred_id", f"top{k+1}_pred_name", f"top{k+1}_count", f"top{k+1}_ratio"]
        )
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Saved confusion report: {out_csv}")
    print("Worst-10 classes by IoU:")
    for r in rows[:10]:
        print(
            f"  {r['class_id']} {r['class_name']}: iou={r['iou']:.4f}, acc={r['acc']:.4f}, "
            f"top1_miscls={r['top1_pred_name']} ({r['top1_ratio']:.3f})"
        )


if __name__ == "__main__":
    main()
