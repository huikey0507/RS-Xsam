#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import random

import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np
from PIL import Image


def build_palette(max_label: int) -> np.ndarray:
    """Build a deterministic color palette for label IDs."""
    palette = np.zeros((max_label + 1, 3), dtype=np.uint8)
    for i in range(max_label + 1):
        if i == 0:
            palette[i] = np.array([0, 0, 0], dtype=np.uint8)
        else:
            # Stable pseudo-random color from label id.
            palette[i] = np.array(
                [
                    (37 * i + 17) % 256,
                    (67 * i + 29) % 256,
                    (97 * i + 53) % 256,
                ],
                dtype=np.uint8,
            )
    return palette


def read_label_map(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.int32)


def read_rgb(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[2] > 3:
        arr = arr[..., :3]
    return arr


def colorize(label_map: np.ndarray, palette: np.ndarray, ignore_index: int) -> np.ndarray:
    safe = label_map.copy()
    safe[safe < 0] = 0
    safe[safe >= len(palette)] = 0
    colored = palette[safe]
    colored[label_map == ignore_index] = np.array([255, 255, 255], dtype=np.uint8)
    return colored


def alpha_blend(rgb: np.ndarray, colored: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    out = (rgb.astype(np.float32) * (1.0 - alpha) + colored.astype(np.float32) * alpha).clip(0, 255)
    return out.astype(np.uint8)


def make_diff_map(gt: np.ndarray, pred: np.ndarray, ignore_index: int) -> np.ndarray:
    valid = gt != ignore_index
    diff = np.zeros((gt.shape[0], gt.shape[1], 3), dtype=np.uint8)

    # TP: green, mismatch: red, ignored: gray
    match = (gt == pred) & valid
    mismatch = (gt != pred) & valid
    ignored = ~valid
    diff[match] = np.array([0, 180, 0], dtype=np.uint8)
    diff[mismatch] = np.array([220, 30, 30], dtype=np.uint8)
    diff[ignored] = np.array([128, 128, 128], dtype=np.uint8)
    return diff


def visualize_one(
    sample_id: str,
    rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    palette: np.ndarray,
    label_name_map: dict[int, str],
    ignore_index: int,
    save_path: Path,
) -> None:
    gt_color = colorize(gt, palette, ignore_index)
    pred_color = colorize(pred, palette, ignore_index)
    gt_overlay = alpha_blend(rgb, gt_color, alpha=0.5)
    pred_overlay = alpha_blend(rgb, pred_color, alpha=0.5)
    diff_map = make_diff_map(gt, pred, ignore_index)

    labels_present = sorted(set(np.unique(gt).tolist() + np.unique(pred).tolist()))
    labels_present = [x for x in labels_present if x != ignore_index and x >= 0]

    fig = plt.figure(figsize=(26, 10), dpi=140)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.05], hspace=0.08, wspace=0.05)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, 0])
    ax5 = fig.add_subplot(gs[1, 1])
    ax6 = fig.add_subplot(gs[1, 2])
    ax7 = fig.add_subplot(gs[:, 3])

    for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:
        ax.axis("off")

    ax1.imshow(rgb)
    ax1.set_title("RGB")
    ax2.imshow(gt_color)
    ax2.set_title("GT Color")
    ax3.imshow(pred_color)
    ax3.set_title("Pred Color")
    ax4.imshow(gt_overlay)
    ax4.set_title("GT Overlay")
    ax5.imshow(pred_overlay)
    ax5.set_title("Pred Overlay")
    ax6.imshow(diff_map)
    ax6.set_title("Diff (Green=Match, Red=Mismatch, Gray=Ignore)")

    ax7.set_title("Label")
    ax7.set_xlim(0, 1)
    ax7.set_ylim(0, 1)
    ax7.axis("off")

    rows = max(1, len(labels_present))
    y = 0.98
    step = min(0.035, 0.9 / rows)
    for label_id in labels_present:
        c = palette[label_id] / 255.0 if label_id < len(palette) else np.array([0, 0, 0], dtype=np.float32)
        label_name = label_name_map.get(label_id, f"unknown_{label_id}")
        ax7.add_patch(patches.Rectangle((0.05, y - step * 0.8), 0.12, step * 0.65, color=c, ec="black", lw=0.4))
        ax7.text(0.2, y - step * 0.45, f"{label_name}", fontsize=9, va="center")
        y -= step
        if y < 0.03:
            break

    gt_valid = gt != ignore_index
    pix_valid = int(gt_valid.sum())
    pix_match = int(((gt == pred) & gt_valid).sum())
    pix_mismatch = pix_valid - pix_match
    acc = (pix_match / pix_valid) if pix_valid > 0 else 0.0
    fig.suptitle(
        f"ID {sample_id} | Valid Pixels: {pix_valid} | Match: {pix_match} | Mismatch: {pix_mismatch} | Pixel Acc: {acc:.4f}",
        fontsize=14,
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize GT vs Pred masks with unified color palette.")
    parser.add_argument(
        "--pred-dir",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/output_mix_val_2_1_closedset/pred_data/panoptic_genseg_pano_predict/mask2",
    )
    parser.add_argument("--gt-dir", default="/mnt_llm_A100/rs-segment-datasets/mix_val/mix_val_2.1/ann_dir/val")
    parser.add_argument("--img-dir", default="/mnt_llm_A100/rs-segment-datasets/mix_val/mix_val_2.1/img_dir/val")
    parser.add_argument(
        "--output-dir",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/output_mix_val_2_1_closedset/compare_gt_pred_20",
    )
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260430)
    parser.add_argument("--ignore-index", type=int, default=255)
    parser.add_argument(
        "--categories-json",
        default="/mnt_llm_A100_V1/shui/LAE/XSAM-public/RS-Xsam-main/assets/pano/annotations_val.json",
    )
    parser.add_argument(
        "--ids",
        nargs="*",
        default=None,
        help="Optional explicit sample ids (without extension), e.g. 11768 11772",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    img_dir = Path(args.img_dir)
    out_dir = Path(args.output_dir)
    categories_json = Path(args.categories_json)

    pred_pngs = sorted(pred_dir.glob("*.png"))
    if not pred_pngs:
        raise FileNotFoundError(f"No prediction PNG found in: {pred_dir}")

    if args.ids:
        selected_ids = args.ids
    else:
        all_ids = [p.stem for p in pred_pngs if (gt_dir / f"{p.stem}.tif").exists() and (img_dir / f"{p.stem}.tif").exists()]
        if len(all_ids) < args.num_samples:
            raise RuntimeError(f"Not enough matched samples: found {len(all_ids)}, requested {args.num_samples}")
        rng = random.Random(args.seed)
        selected_ids = rng.sample(all_ids, args.num_samples)

    max_label = 255
    palette = build_palette(max_label=max_label)
    label_name_map: dict[int, str] = {}
    with categories_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    for cat in data.get("categories", []):
        cid = int(cat["id"])
        label_name_map[cid] = str(cat["name"])
    label_name_map[0] = label_name_map.get(0, "background")

    generated = 0
    for sid in selected_ids:
        pred_path = pred_dir / f"{sid}.png"
        gt_path = gt_dir / f"{sid}.tif"
        img_path = img_dir / f"{sid}.tif"
        if not pred_path.exists() or not gt_path.exists() or not img_path.exists():
            continue

        pred = read_label_map(pred_path)
        gt = read_label_map(gt_path)
        rgb = read_rgb(img_path)

        if pred.shape != gt.shape:
            # Safety guard in case of dimension mismatch.
            h = min(pred.shape[0], gt.shape[0])
            w = min(pred.shape[1], gt.shape[1])
            pred = pred[:h, :w]
            gt = gt[:h, :w]
            rgb = rgb[:h, :w]
        else:
            rgb = rgb[: pred.shape[0], : pred.shape[1]]

        save_path = out_dir / f"{sid}_compare.png"
        visualize_one(
            sample_id=sid,
            rgb=rgb,
            gt=gt,
            pred=pred,
            palette=palette,
            label_name_map=label_name_map,
            ignore_index=args.ignore_index,
            save_path=save_path,
        )
        generated += 1

    print(f"Generated {generated} comparison images at: {out_dir}")
    print(f"Sample IDs: {selected_ids}")


if __name__ == "__main__":
    main()
