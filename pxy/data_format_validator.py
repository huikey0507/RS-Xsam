#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOTA数据集X-SAM格式验证脚本
用于检查转换后的数据格式是否正确
"""

import os
import json
import numpy as np
from PIL import Image
from pathlib import Path
import argparse

class SotaDataValidator:
    """SOTA数据集格式验证器"""
    
    def __init__(self, data_root):
        self.data_root = Path(data_root)
        self.errors = []
        self.warnings = []
        
    def validate_all(self):
        """验证所有数据格式"""
        print("🔍 开始验证SOTA数据集格式...")
        print(f"数据根目录: {self.data_root}")
        
        # 检查目录结构
        self._validate_directory_structure()
        
        # 检查图像文件
        self._validate_images()
        
        # 检查全景分割标签
        self._validate_panoptic_labels()
        
        # 检查标注文件
        self._validate_annotations()
        
        # 检查数据集信息
        self._validate_dataset_info()
        
        # 检查数据一致性
        self._validate_data_consistency()
        
        # 输出验证结果
        self._print_validation_results()
        
        return len(self.errors) == 0
    
    def _validate_directory_structure(self):
        """验证目录结构"""
        print("\n📁 验证目录结构...")
        
        required_dirs = ["images", "panoptic_labels", "annotations"]
        for dir_name in required_dirs:
            dir_path = self.data_root / dir_name
            if not dir_path.exists():
                self.errors.append(f"缺少必需目录: {dir_name}")
            elif not dir_path.is_dir():
                self.errors.append(f"{dir_name} 不是目录")
            else:
                print(f"  ✓ {dir_name}/ 目录存在")
    
    def _validate_images(self):
        """验证图像文件"""
        print("\n🖼️  验证图像文件...")
        
        images_dir = self.data_root / "images"
        if not images_dir.exists():
            self.errors.append("图像目录不存在")
            return
        
        image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.tif"))
        if not image_files:
            self.errors.append("图像目录中没有找到图像文件")
            return
        
        print(f"  找到 {len(image_files)} 个图像文件")
        
        # 检查前几个图像
        for i, img_file in enumerate(image_files[:5]):
            try:
                with Image.open(img_file) as img:
                    width, height = img.size
                    mode = img.mode
                    print(f"  ✓ {img_file.name}: {width}x{height}, {mode}")
                    
                    if mode not in ['RGB', 'L']:
                        self.warnings.append(f"图像 {img_file.name} 不是RGB或灰度模式: {mode}")
                        
            except Exception as e:
                self.errors.append(f"无法打开图像 {img_file.name}: {e}")
    
    def _validate_panoptic_labels(self):
        """验证全景分割标签"""
        print("\n🏷️  验证全景分割标签...")
        
        labels_dir = self.data_root / "panoptic_labels"
        if not labels_dir.exists():
            self.errors.append("全景分割标签目录不存在")
            return
        
        label_files = list(labels_dir.glob("*.png"))
        if not label_files:
            self.errors.append("全景分割标签目录中没有找到标签文件")
            return
        
        print(f"  找到 {len(label_files)} 个标签文件")
        
        # 检查前几个标签
        for i, label_file in enumerate(label_files[:5]):
            try:
                with Image.open(label_file) as label:
                    width, height = label.size
                    mode = label.mode
                    print(f"  ✓ {label_file.name}: {width}x{height}, {mode}")
                    
                    if mode != 'RGB':
                        self.warnings.append(f"标签 {label_file.name} 不是RGB模式: {mode}")
                    else:
                        # 检查RGB值范围
                        label_array = np.array(label)
                        min_val = label_array.min()
                        max_val = label_array.max()
                        print(f"    RGB值范围: [{min_val}, {max_val}]")
                        
            except Exception as e:
                self.errors.append(f"无法打开标签 {label_file.name}: {e}")
    
    def _validate_annotations(self):
        """验证标注文件"""
        print("\n📋 验证标注文件...")
        
        ann_file = self.data_root / "annotations" / "panoptic_annotations.json"
        if not ann_file.exists():
            self.errors.append("标注文件不存在")
            return
        
        try:
            with open(ann_file, 'r', encoding='utf-8') as f:
                annotations = json.load(f)
            
            # 检查基本结构
            required_keys = ["images", "categories"]
            for key in required_keys:
                if key not in annotations:
                    self.errors.append(f"标注文件缺少必需字段: {key}")
                    return
            
            print(f"  ✓ 标注文件结构正确")
            print(f"  图像数量: {len(annotations['images'])}")
            print(f"  类别数量: {len(annotations['categories'])}")
            
            # 检查类别信息
            categories = annotations['categories']
            thing_cats = [cat for cat in categories if cat.get('isthing', False)]
            stuff_cats = [cat for cat in categories if not cat.get('isthing', False)]
            
            print(f"  Thing类别: {len(thing_cats)}")
            print(f"  Stuff类别: {len(stuff_cats)}")
            
            # 检查类别ID范围
            cat_ids = [cat['id'] for cat in categories]
            if cat_ids:
                min_id = min(cat_ids)
                max_id = max(cat_ids)
                print(f"  类别ID范围: [{min_id}, {max_id}]")
                
                if max_id >= 39:
                    self.warnings.append(f"类别ID超出预期范围: {max_id} >= 39")
            
        except Exception as e:
            self.errors.append(f"无法解析标注文件: {e}")
    
    def _validate_dataset_info(self):
        """验证数据集信息文件"""
        print("\nℹ️  验证数据集信息...")
        
        info_file = self.data_root / "dataset_info.json"
        if not info_file.exists():
            self.warnings.append("数据集信息文件不存在")
            return
        
        try:
            with open(info_file, 'r', encoding='utf-8') as f:
                info = json.load(f)
            
            print(f"  ✓ 数据集信息文件存在")
            print(f"  数据集名称: {info.get('name', 'N/A')}")
            print(f"  图像数量: {info.get('num_images', 'N/A')}")
            print(f"  标签数量: {info.get('num_labels', 'N/A')}")
            
        except Exception as e:
            self.warnings.append(f"无法解析数据集信息文件: {e}")
    
    def _validate_data_consistency(self):
        """验证数据一致性"""
        print("\n🔗 验证数据一致性...")
        
        # 检查图像和标签数量是否匹配
        images_dir = self.data_root / "images"
        labels_dir = self.data_root / "panoptic_labels"
        
        if images_dir.exists() and labels_dir.exists():
            image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.tif"))
            label_files = list(labels_dir.glob("*.png"))
            
            if len(image_files) != len(label_files):
                self.warnings.append(f"图像和标签数量不匹配: 图像{len(image_files)}个, 标签{len(label_files)}个")
            else:
                print(f"  ✓ 图像和标签数量匹配: {len(image_files)}个")
            
            # 检查文件名是否匹配
            image_names = {f.stem for f in image_files}
            label_names = {f.stem for f in label_files}
            
            missing_labels = image_names - label_names
            missing_images = label_names - image_names
            
            if missing_labels:
                self.warnings.append(f"缺少标签文件: {len(missing_labels)}个图像没有对应标签")
            if missing_images:
                self.warnings.append(f"缺少图像文件: {len(missing_images)}个标签没有对应图像")
            
            if not missing_labels and not missing_images:
                print(f"  ✓ 图像和标签文件名完全匹配")
    
    def _print_validation_results(self):
        """输出验证结果"""
        print("\n" + "="*50)
        print("📊 验证结果汇总")
        print("="*50)
        
        if self.errors:
            print(f"❌ 发现 {len(self.errors)} 个错误:")
            for error in self.errors:
                print(f"  - {error}")
        
        if self.warnings:
            print(f"⚠️  发现 {len(self.warnings)} 个警告:")
            for warning in self.warnings:
                print(f"  - {warning}")
        
        if not self.errors and not self.warnings:
            print("🎉 所有验证通过！数据格式完全正确。")
        elif not self.errors:
            print("✅ 验证通过，但有一些警告需要注意。")
        else:
            print("❌ 验证失败，请修复上述错误后重新验证。")
        
        print("="*50)

def main():
    parser = argparse.ArgumentParser(description="验证SOTA数据集X-SAM格式")
    parser.add_argument("--data_root", type=str, 
                       default="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/",
                       help="数据根目录路径")
    
    args = parser.parse_args()
    
    validator = SotaDataValidator(args.data_root)
    success = validator.validate_all()
    
    if success:
        print("\n🚀 数据格式验证成功！可以开始训练X-SAM。")
    else:
        print("\n⚠️  数据格式验证失败，请修复问题后重新验证。")
    
    return 0 if success else 1

if __name__ == "__main__":
    exit(main()) 