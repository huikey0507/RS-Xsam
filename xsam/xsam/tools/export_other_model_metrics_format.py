#!/usr/bin/env python3
"""Convert per-class semseg metrics to the same CSV layout as other_model_metrics.csv."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export per-class metrics to the other_model_metrics.csv layout."
    )
    parser.add_argument(
        "--per-class-csv",
        required=True,
        type=str,
        help="CSV from eval_semseg_from_mask2.py, with columns class_id,class_name,acc,iou.",
    )
    parser.add_argument(
        "--template-csv",
        required=True,
        type=str,
        help="Reference CSV whose row order/Chinese names should be preserved.",
    )
    parser.add_argument(
        "--output-csv",
        required=True,
        type=str,
        help="Path to write the converted CSV.",
    )
    return parser.parse_args()


def load_per_class_metrics(path: Path) -> dict[int, tuple[float, float]]:
    metrics: dict[int, tuple[float, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            class_id = int(row["class_id"])
            acc = float(row["acc"])
            iou = float(row["iou"])
            metrics[class_id] = (acc, iou)
    return metrics


def main() -> None:
    args = parse_args()
    per_class_csv = Path(args.per_class_csv)
    template_csv = Path(args.template_csv)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    metrics = load_per_class_metrics(per_class_csv)

    rows_out = []
    with template_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seq = int(row["序号"])
            # other_model_metrics.csv row index 0..N-1 maps to pano class ids 1..N.
            class_id = seq + 1
            acc, iou = metrics.get(class_id, (0.0, 0.0))
            rows_out.append(
                {
                    "序号": seq,
                    "acc": acc,
                    "iou": iou,
                    "name": row["name"],
                }
            )

    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["序号", "acc", "iou", "name"])
        writer.writeheader()
        writer.writerows(rows_out)

    covered = sum(1 for row in rows_out if float(row["acc"]) > 0 or float(row["iou"]) > 0)
    print(f"Template rows: {len(rows_out)}")
    print(f"Rows filled with non-zero metrics: {covered}")
    print(f"Output CSV: {output_csv}")


if __name__ == "__main__":
    main()
