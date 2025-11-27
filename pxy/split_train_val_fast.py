#!/usr/bin/env python3
"""
快速分割SOTA数据集为训练集和验证集（使用rsync加速）
"""

import json
import random
import subprocess
from pathlib import Path
import argparse
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("⚠️  tqdm库未安装，将使用简单进度显示")
    print("   安装命令: pip install tqdm")

def split_dataset_fast(annotations_path, val_ratio=0.2, seed=42):
    """
    快速分割数据集为训练集和验证集
    
    Args:
        annotations_path: 标注文件路径
        val_ratio: 验证集比例 (0.0-1.0)
        seed: 随机种子
    """
    
    # 设置随机种子
    random.seed(seed)
    
    print(f"🔍 开始快速分割数据集...")
    print(f"📁 标注文件: {annotations_path}")
    print(f"📊 验证集比例: {val_ratio:.1%}")
    print(f"🎲 随机种子: {seed}")
    print("-" * 50)
    
    # 读取标注文件
    with open(annotations_path, 'r', encoding='utf-8') as f:
        annotations = json.load(f)
    
    # 获取所有图像
    images = annotations.get('images', [])
    categories = annotations.get('categories', [])
    
    print(f"📸 总图像数量: {len(images)}")
    print(f"🏷️  类别数量: {len(categories)}")
    
    # 随机打乱图像顺序
    random.shuffle(images)
    
    # 计算分割点
    split_point = int(len(images) * (1 - val_ratio))
    train_images = images[:split_point]
    val_images = images[split_point:]
    
    print(f"🚂 训练集图像数量: {len(train_images)}")
    print(f"✅ 验证集图像数量: {len(val_images)}")
    
    # 获取所有标注信息
    all_annotations = annotations.get('annotations', [])
    
    # 根据图像ID筛选对应的标注
    train_image_ids = {img['id'] for img in train_images}
    val_image_ids = {img['id'] for img in val_images}
    
    train_annotations_list = [ann for ann in all_annotations if ann.get('image_id') in train_image_ids]
    val_annotations_list = [ann for ann in all_annotations if ann.get('image_id') in val_image_ids]
    
    print(f"   📝 训练集标注数量: {len(train_annotations_list)}")
    print(f"   📝 验证集标注数量: {len(val_annotations_list)}")
    
    # 创建训练集标注
    train_annotations = {
        "info": annotations.get("info", {}),
        "licenses": annotations.get("licenses", []),
        "categories": categories,
        "images": train_images,
        "annotations": train_annotations_list  # 添加标注信息
    }
    
    # 创建验证集标注
    val_annotations = {
        "info": annotations.get("info", {}),
        "licenses": annotations.get("licenses", []),
        "categories": categories,
        "images": val_images,
        "annotations": val_annotations_list  # 添加标注信息
    }
    
    # 保存分割后的标注文件
    base_path = Path(annotations_path).parent
    train_annotations_path = base_path / "train_annotations.json"
    val_annotations_path = base_path / "val_annotations.json"
    
    with open(train_annotations_path, 'w', encoding='utf-8') as f:
        json.dump(train_annotations, f, indent=2, ensure_ascii=False)
    
    with open(val_annotations_path, 'w', encoding='utf-8') as f:
        json.dump(val_annotations, f, indent=2, ensure_ascii=False)
    
    print(f"💾 训练集标注已保存: {train_annotations_path}")
    print(f"💾 验证集标注已保存: {val_annotations_path}")
    
    # 创建训练集和验证集目录
    train_dir = base_path / "train"
    val_dir = base_path / "val"
    
    train_dir.mkdir(exist_ok=True)
    val_dir.mkdir(exist_ok=True)
    
    # 创建子目录
    (train_dir / "images").mkdir(exist_ok=True)
    (train_dir / "panoptic_labels").mkdir(exist_ok=True)
    (val_dir / "images").mkdir(exist_ok=True)
    (val_dir / "panoptic_labels").mkdir(exist_ok=True)
    
    # 使用rsync快速复制文件
    print("📁 开始快速复制文件（使用rsync）...")
    
    # 复制训练集文件
    print(f"🚂 复制训练集文件...")
    train_image_src = base_path / "images"
    train_label_src = base_path / "panoptic_labels"
    
    # 创建训练集图像文件列表
    train_image_list = base_path / "train_image_list.txt"
    with open(train_image_list, 'w') as f:
        for img_info in train_images:
            f.write(f"{img_info['file_name']}\n")
    
    # 使用rsync复制训练集图像
    try:
        cmd = [
            "rsync", "-av", "--files-from", str(train_image_list),
            str(train_image_src) + "/", str(train_dir / "images") + "/"
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        print("   ✅ 训练集图像复制完成")
    except subprocess.CalledProcessError as e:
        print(f"   ❌ 训练集图像复制失败: {e}")
        return None, None
    
    # 复制训练集标签（需要转换文件名）
    print("   📝 复制训练集标签...")
    for img_info in train_images:
        img_name = img_info['file_name']
        label_src = train_label_src / Path(img_name).with_suffix('.png')
        if label_src.exists():
            label_dst = train_dir / "panoptic_labels" / Path(img_name).with_suffix('.png')
            label_dst.symlink_to(label_src)  # 使用软链接，节省空间和时间
    
    print("   ✅ 训练集标签复制完成")
    
    # 复制验证集文件
    print(f"✅ 复制验证集文件...")
    val_image_src = base_path / "images"
    val_label_src = base_path / "panoptic_labels"
    
    # 创建验证集图像文件列表
    val_image_list = base_path / "val_image_list.txt"
    with open(val_image_list, 'w') as f:
        for img_info in val_images:
            f.write(f"{img_info['file_name']}\n")
    
    # 使用rsync复制验证集图像
    try:
        cmd = [
            "rsync", "-av", "--files-from", str(val_image_list),
            str(val_image_src) + "/", str(val_dir / "images") + "/"
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        print("   ✅ 验证集图像复制完成")
    except subprocess.CalledProcessError as e:
        print(f"   ❌ 验证集图像复制失败: {e}")
        return None, None
    
    # 复制验证集标签
    print("   📝 复制验证集标签...")
    for img_info in val_images:
        img_name = img_info['file_name']
        label_src = val_label_src / Path(img_name).with_suffix('.png')
        if label_src.exists():
            label_dst = val_dir / "panoptic_labels" / Path(img_name).with_suffix('.png')
            label_dst.symlink_to(label_src)  # 使用软链接
    
    print("   ✅ 验证集标签复制完成")
    
    # 清理临时文件
    train_image_list.unlink(missing_ok=True)
    val_image_list.unlink(missing_ok=True)
    
    print("✅ 所有文件快速复制完成！")
    
    # 创建数据集信息文件
    dataset_info = {
        "train": {
            "images_count": len(train_images),
            "annotations_path": str(train_annotations_path),
            "images_dir": str(train_dir / "images"),
            "labels_dir": str(train_dir / "panoptic_labels")
        },
        "val": {
            "images_count": len(val_images),
            "annotations_path": str(val_annotations_path),
            "images_dir": str(val_dir / "images"),
            "labels_dir": str(val_dir / "panoptic_labels")
        },
        "total_images": len(images),
        "categories_count": len(categories),
        "split_ratio": val_ratio,
        "seed": seed,
        "note": "使用软链接节省存储空间"
    }
    
    dataset_info_path = base_path / "dataset_split_info.json"
    with open(dataset_info_path, 'w', encoding='utf-8') as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
    
    print(f"📋 数据集信息已保存: {dataset_info_path}")
    
    return train_annotations_path, val_annotations_path

def main():
    parser = argparse.ArgumentParser(description="快速分割SOTA数据集为训练集和验证集")
    parser.add_argument("--annotations", type=str, 
                       default="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/annotations.json",
                       help="标注文件路径")
    parser.add_argument("--val_ratio", type=float, default=0.2,
                       help="验证集比例 (0.0-1.0)")
    parser.add_argument("--seed", type=int, default=42,
                       help="随机种子")
    
    args = parser.parse_args()
    
    try:
        train_path, val_path = split_dataset_fast(args.annotations, args.val_ratio, args.seed)
        if train_path and val_path:
            print("\n🎉 数据集快速分割完成！")
            print(f"🚂 训练集: {train_path}")
            print(f"✅ 验证集: {val_path}")
            print("💡 提示: 标签文件使用软链接，节省存储空间")
        else:
            print("❌ 分割失败")
        
    except Exception as e:
        print(f"❌ 分割失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 