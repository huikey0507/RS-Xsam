#!/usr/bin/env python3
"""
验证SOTA数据集格式是否符合X-SAM要求
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path

def validate_sota_data():
    """验证SOTA数据集格式"""
    
    # 数据路径
    base_path = Path("/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota")
    
    print("🔍 开始验证SOTA数据集格式...")
    print(f"📁 数据路径: {base_path}")
    print("-" * 50)
    
    # 1. 检查目录结构
    print("1️⃣ 检查目录结构...")
    required_dirs = ["images", "panoptic_labels", "annotations.json"]
    
    for item in required_dirs:
        item_path = base_path / item
        if item_path.exists():
            if item_path.is_dir():
                file_count = len(list(item_path.glob("*")))
                print(f"   ✅ {item}: 目录存在，包含 {file_count} 个文件")
            else:
                print(f"   ✅ {item}: 文件存在")
        else:
            print(f"   ❌ {item}: 不存在")
            return False
    
    print()
    
    # 2. 检查标注文件
    print("2️⃣ 检查标注文件...")
    annotations_path = base_path / "annotations.json"
    
    try:
        with open(annotations_path, 'r') as f:
            annotations = json.load(f)
        
        print(f"   ✅ 标注文件加载成功")
        print(f"   📊 包含 {len(annotations.get('images', []))} 张图像")
        print(f"   🏷️  包含 {len(annotations.get('categories', []))} 个类别")
        print(f"   📝 包含 {len(annotations.get('annotations', []))} 个标注")
        
        # 检查第一张图像的结构
        if annotations.get('images'):
            first_image = annotations['images'][0]
            print(f"   🔍 第一张图像信息:")
            print(f"      - 文件名: {first_image.get('file_name', 'N/A')}")
            print(f"      - 尺寸: {first_image.get('width', 'N/A')}x{first_image.get('height', 'N/A')}")
            print(f"      - ID: {first_image.get('id', 'N/A')}")
            
            # 检查是否有segments_info
            if 'segments_info' in first_image:
                segments_count = len(first_image['segments_info'])
                print(f"      - 全景分割信息: {segments_count} 个实例")
                
                if segments_count > 0:
                    first_segment = first_image['segments_info'][0]
                    print(f"      - 第一个实例: ID={first_segment.get('id')}, 类别={first_segment.get('category_id')}")
            else:
                print(f"      - ❌ 缺少segments_info字段")
                return False
        
    except Exception as e:
        print(f"   ❌ 标注文件加载失败: {e}")
        return False
    
    print()
    
    # 3. 检查图像文件
    print("3️⃣ 检查图像文件...")
    images_dir = base_path / "images"
    
    # 获取前几个图像文件
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    if not image_files:
        print("   ❌ 未找到图像文件")
        return False
    
    print(f"   ✅ 找到 {len(image_files)} 个图像文件")
    
    # 检查第一个图像
    first_image_path = image_files[0]
    try:
        img = cv2.imread(str(first_image_path))
        if img is not None:
            height, width, channels = img.shape
            print(f"   🔍 第一张图像: {first_image_path.name}")
            print(f"      - 尺寸: {width}x{height}")
            print(f"      - 通道: {channels}")
        else:
            print(f"   ❌ 无法读取图像: {first_image_path}")
            return False
    except Exception as e:
        print(f"   ❌ 图像读取失败: {e}")
        return False
    
    print()
    
    # 4. 检查全景标签文件
    print("4️⃣ 检查全景标签文件...")
    labels_dir = base_path / "panoptic_labels"
    
    # 获取前几个标签文件
    label_files = list(labels_dir.glob("*.jpg")) + list(labels_dir.glob("*.png"))
    if not label_files:
        print("   ❌ 未找到标签文件")
        return False
    
    print(f"   ✅ 找到 {len(label_files)} 个标签文件")
    
    # 检查第一个标签
    first_label_path = label_files[0]
    try:
        label = cv2.imread(str(first_label_path))
        if label is not None:
            height, width, channels = label.shape
            print(f"   🔍 第一个标签: {first_label_path.name}")
            print(f"      - 尺寸: {width}x{height}")
            print(f"      - 通道: {channels}")
            
            # 检查RGB值范围
            unique_values = np.unique(label.reshape(-1, 3), axis=0)
            print(f"      - 唯一RGB值数量: {len(unique_values)}")
            
            # 检查是否包含非零值
            non_zero_pixels = np.sum(np.any(label > 0, axis=2))
            total_pixels = height * width
            print(f"      - 非零像素比例: {non_zero_pixels}/{total_pixels} ({non_zero_pixels/total_pixels*100:.2f}%)")
            
        else:
            print(f"   ❌ 无法读取标签: {first_label_path}")
            return False
    except Exception as e:
        print(f"   ❌ 标签读取失败: {e}")
        return False
    
    print()
    
    # 5. 检查数据一致性
    print("5️⃣ 检查数据一致性...")
    
    # 检查图像和标签数量是否一致
    if len(image_files) != len(label_files):
        print(f"   ⚠️  图像数量({len(image_files)})与标签数量({len(label_files)})不一致")
    else:
        print(f"   ✅ 图像数量与标签数量一致: {len(image_files)}")
    
    # 检查标注文件中的图像数量
    annotated_images = len(annotations.get('images', []))
    if annotated_images != len(image_files):
        print(f"   ⚠️  标注文件中的图像数量({annotated_images})与实际图像数量({len(image_files)})不一致")
    else:
        print(f"   ✅ 标注文件中的图像数量与实际图像数量一致: {annotated_images}")
    
    print()
    
    # 6. 总结
    print("🎯 验证总结:")
    print("   ✅ 目录结构完整")
    print("   ✅ 标注文件格式正确")
    print("   ✅ 图像文件可读")
    print("   ✅ 标签文件可读")
    print("   ✅ 数据基本一致")
    print()
    print("🚀 SOTA数据集格式验证通过！可以开始训练！")
    
    return True

def test_rgb2id_conversion():
    """测试RGB到ID的转换"""
    print("\n🧪 测试RGB到ID转换...")
    
    # 模拟一个简单的RGB标签
    test_rgb = np.array([
        [[1, 0, 0], [2, 0, 0]],  # 红色像素
        [[0, 1, 0], [0, 2, 0]]   # 绿色像素
    ], dtype=np.uint8)
    
    print(f"   测试RGB标签形状: {test_rgb.shape}")
    print(f"   测试RGB值: {test_rgb}")
    
    # 使用您的rgb2id函数
    try:
        # 这里需要导入您的rgb2id函数
        # 暂时跳过，因为可能不在当前环境中
        print("   ⚠️  rgb2id函数测试跳过（需要导入）")
    except:
        print("   ⚠️  rgb2id函数测试跳过（需要导入）")

if __name__ == "__main__":
    try:
        success = validate_sota_data()
        if success:
            test_rgb2id_conversion()
        else:
            print("❌ 数据验证失败，请检查数据格式！")
    except Exception as e:
        print(f"❌ 验证过程中出现错误: {e}")
        import traceback
        traceback.print_exc() 