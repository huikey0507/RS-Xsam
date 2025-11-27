#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速数据格式检查脚本
用于快速验证SOTA数据集转换为X-SAM格式后是否正确
"""

import os
import json
from pathlib import Path

def quick_check(data_root):
    """快速检查数据格式"""
    data_root = Path(data_root)
    
    print("🔍 快速检查SOTA数据集格式...")
    print(f"数据根目录: {data_root}")
    
    # 检查基本目录结构
    required_dirs = ["images", "panoptic_labels", "annotations"]
    missing_dirs = []
    
    for dir_name in required_dirs:
        dir_path = data_root / dir_name
        if not dir_path.exists():
            missing_dirs.append(dir_name)
        else:
            print(f"✓ {dir_name}/ 目录存在")
    
    if missing_dirs:
        print(f"❌ 缺少目录: {missing_dirs}")
        return False
    
    # 检查文件数量
    images_dir = data_root / "images"
    labels_dir = data_root / "panoptic_labels"
    
    if images_dir.exists():
        image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.tif"))
        print(f"✓ 图像文件: {len(image_files)}个")
    
    if labels_dir.exists():
        label_files = list(labels_dir.glob("*.png"))
        print(f"✓ 标签文件: {len(label_files)}个")
    
    # 检查标注文件
    ann_file = data_root / "annotations" / "panoptic_annotations.json"
    if ann_file.exists():
        try:
            with open(ann_file, 'r', encoding='utf-8') as f:
                annotations = json.load(f)
            
            if "images" in annotations and "categories" in annotations:
                print(f"✓ 标注文件格式正确")
                print(f"  图像数量: {len(annotations['images'])}")
                print(f"  类别数量: {len(annotations['categories'])}")
                
                # 检查类别分布
                categories = annotations['categories']
                thing_cats = [cat for cat in categories if cat.get('isthing', False)]
                stuff_cats = [cat for cat in categories if not cat.get('isthing', False)]
                
                print(f"  Thing类别: {len(thing_cats)}")
                print(f"  Stuff类别: {len(stuff_cats)}")
                
                return True
            else:
                print("❌ 标注文件格式不正确")
                return False
                
        except Exception as e:
            print(f"❌ 无法读取标注文件: {e}")
            return False
    else:
        print("❌ 标注文件不存在")
        return False

def main():
    # 默认检查路径
    default_path = "/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/"
    
    # 检查默认路径是否存在
    if os.path.exists(default_path):
        print(f"使用默认路径: {default_path}")
        success = quick_check(default_path)
    else:
        print(f"默认路径不存在: {default_path}")
        print("请手动指定数据路径:")
        print("python quick_format_check.py --data_root /path/to/your/data")
        return
    
    if success:
        print("\n🎉 数据格式检查通过！")
        print("您的数据已经准备好用于X-SAM第一阶段训练。")
    else:
        print("\n❌ 数据格式检查失败！")
        print("请检查数据转换过程，确保所有必需文件都存在且格式正确。")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--data_root":
        if len(sys.argv) > 2:
            data_path = sys.argv[2]
            success = quick_check(data_path)
            if success:
                print("\n🎉 数据格式检查通过！")
            else:
                print("\n❌ 数据格式检查失败！")
        else:
            print("请指定数据路径: --data_root /path/to/your/data")
    else:
        main() 