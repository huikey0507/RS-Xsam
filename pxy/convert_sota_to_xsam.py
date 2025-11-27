import os
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image

def convert_sota_to_xsam_format(
    source_root="/mnt_llm_A100_V1/pxy/data/landdiscover_panoptic/train/SOTA/gt_remap_panoptic_coco_dense/",
    target_root="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/"
):
    """将SOTA数据集转换为X-SAM格式"""
    
    print(f"开始转换SOTA数据集...")
    print(f"源目录: {source_root}")
    print(f"目标目录: {target_root}")
    
    # 创建目标目录
    target_dir = Path(target_root)
    target_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建子目录
    (target_dir / "images").mkdir(exist_ok=True)
    (target_dir / "panoptic_labels").mkdir(exist_ok=True)
    (target_dir / "annotations").mkdir(exist_ok=True)
    
    # 复制图像
    img_source = Path(source_root) / "img"
    img_target = target_dir / "images"
    if img_source.exists():
        print(f"复制图像文件...")
        shutil.copytree(img_source, img_target, dirs_exist_ok=True)
        print(f"图像文件复制完成: {img_target}")
    else:
        print(f"警告: 图像目录不存在: {img_source}")
    
    # 复制全景分割标签
    seg_source = Path(source_root) / "panoptic_rgb_ids"
    seg_target = target_dir / "panoptic_labels"
    if seg_source.exists():
        print(f"复制全景分割标签...")
        shutil.copytree(seg_source, seg_target, dirs_exist_ok=True)
        print(f"全景分割标签复制完成: {seg_target}")
    else:
        print(f"警告: 全景分割标签目录不存在: {seg_source}")
    
    # 转换标注格式
    ann_source = Path(source_root) / "annotations" / "panoptic_annotations.json"
    if ann_source.exists():
        print(f"转换标注格式...")
        convert_annotations(ann_source, target_dir)
    else:
        print(f"警告: 标注文件不存在: {ann_source}")
    
    # 创建数据集信息文件
    create_dataset_info(target_dir)
    
    print(f"SOTA数据集转换完成！")
    print(f"目标目录: {target_dir}")
    print(f"请检查以下文件:")
    print(f"  - 图像: {target_dir}/images/")
    print(f"  - 全景分割标签: {target_dir}/panoptic_labels/")
    print(f"  - 标注: {target_dir}/annotations/")
    print(f"  - 数据集信息: {target_dir}/dataset_info.json")

def convert_annotations(ann_source, target_dir):
    """转换标注格式为X-SAM兼容格式"""
    
    # 读取原始标注
    with open(ann_source, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
    
    # 创建X-SAM兼容的标注
    xsam_annotations = []
    
    for img_info in coco_data['images']:
        # 找到对应的标注
        img_annotations = [
            ann for ann in coco_data['annotations'] 
            if ann['image_id'] == img_info['id']
        ]
        
        # 创建X-SAM格式的标注
        xsam_ann = {
            "file_name": img_info['file_name'],
            "image_id": img_info['id'],
            "height": img_info['height'],
            "width": img_info['width'],
            "segments_info": []
        }
        
        for ann in img_annotations:
            # 解码全景分割ID
            panoptic_id = ann['id']
            class_id = panoptic_id >> 17
            instance_id = panoptic_id & ((1 << 17) - 1)
            
            xsam_ann['segments_info'].append({
                "id": int(panoptic_id),
                "category_id": int(class_id),
                "isthing": class_id < 29,  # 0-28是thing类别
                "area": ann['area'],
                "bbox": ann['bbox']
            })
        
        xsam_annotations.append(xsam_ann)
    
    # 创建类别信息
    categories = []
    for cat in coco_data['categories']:
        if cat['id'] < 39:  # 只保留39个类别
            categories.append({
                "id": cat['id'],
                "name": cat['name'],
                "isthing": cat['id'] < 29,
                "supercategory": "stuff" if cat['id'] >= 29 else "thing"
            })
    
    # 保存X-SAM格式标注
    xsam_data = {
        "images": xsam_annotations,
        "categories": categories
    }
    
    ann_output = target_dir / "annotations" / "panoptic_annotations.json"
    with open(ann_output, 'w', encoding='utf-8') as f:
        json.dump(xsam_data, f, indent=2, ensure_ascii=False)
    
    print(f"标注转换完成: {ann_output}")

def create_dataset_info(target_dir):
    """创建数据集信息文件"""
    
    # 统计文件数量
    images_dir = target_dir / "images"
    labels_dir = target_dir / "panoptic_labels"
    
    image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.tif"))
    label_files = list(labels_dir.glob("*.png"))
    
    dataset_info = {
        "name": "SOTA_LandCover",
        "description": "SOTA数据集转换的X-SAM格式",
        "num_images": len(image_files),
        "num_labels": len(label_files),
        "categories": {
            "num_things": 29,  # 0-28
            "num_stuff": 10,   # 29-38
            "total": 39
        },
        "encoding": {
            "type": "RGB位移编码",
            "formula": "object_id = (class_id << 17) + instance_id",
            "decoder": "class_id = object_id >> 17, instance_id = object_id & ((1 << 17) - 1)"
        },
        "paths": {
            "images": "images/",
            "panoptic_labels": "panoptic_labels/",
            "annotations": "annotations/panoptic_annotations.json"
        }
    }
    
    # 保存数据集信息
    info_file = target_dir / "dataset_info.json"
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(dataset_info, f, indent=2, ensure_ascii=False)
    
    print(f"数据集信息创建完成: {info_file}")

if __name__ == "__main__":
    convert_sota_to_xsam_format() 