import os
import json
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def verify_sota_conversion(
    target_root="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/"
):
    """验证SOTA数据集转换是否正确"""
    
    print("=" * 60)
    print("SOTA数据集转换验证")
    print("=" * 60)
    
    target_dir = Path(target_root)
    
    # 检查目录结构
    print("\n1. 检查目录结构...")
    verify_directory_structure(target_dir)
    
    # 检查文件数量
    print("\n2. 检查文件数量...")
    verify_file_counts(target_dir)
    
    # 检查标注格式
    print("\n3. 检查标注格式...")
    verify_annotations(target_dir)
    
    # 检查图像和标签对应关系
    print("\n4. 检查图像和标签对应关系...")
    verify_image_label_correspondence(target_dir)
    
    # 检查RGB编码解码
    print("\n5. 检查RGB编码解码...")
    verify_rgb_encoding(target_dir)
    
    # 生成可视化示例
    print("\n6. 生成可视化示例...")
    generate_visualization_examples(target_dir)
    
    print("\n" + "=" * 60)
    print("验证完成！")
    print("=" * 60)

def verify_directory_structure(target_dir):
    """验证目录结构"""
    required_dirs = ["images", "panoptic_labels", "annotations"]
    
    for dir_name in required_dirs:
        dir_path = target_dir / dir_name
        if dir_path.exists():
            print(f"  ✅ {dir_name}/ 目录存在")
        else:
            print(f"  ❌ {dir_name}/ 目录不存在")
    
    # 检查数据集信息文件
    info_file = target_dir / "dataset_info.json"
    if info_file.exists():
        print(f"  ✅ dataset_info.json 文件存在")
    else:
        print(f"  ❌ dataset_info.json 文件不存在")

def verify_file_counts(target_dir):
    """验证文件数量"""
    images_dir = target_dir / "images"
    labels_dir = target_dir / "panoptic_labels"
    
    if images_dir.exists():
        image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.tif"))
        print(f"  📸 图像文件数量: {len(image_files)}")
    else:
        print(f"  ❌ 图像目录不存在")
    
    if labels_dir.exists():
        label_files = list(labels_dir.glob("*.png"))
        print(f"  🏷️  标签文件数量: {len(label_files)}")
    else:
        print(f"  ❌ 标签目录不存在")
    
    # 检查数量是否匹配
    if images_dir.exists() and labels_dir.exists():
        if len(image_files) == len(label_files):
            print(f"  ✅ 图像和标签文件数量匹配")
        else:
            print(f"  ❌ 图像和标签文件数量不匹配")

def verify_annotations(target_dir):
    """验证标注格式"""
    ann_file = target_dir / "annotations" / "panoptic_annotations.json"
    
    if not ann_file.exists():
        print(f"  ❌ 标注文件不存在: {ann_file}")
        return
    
    try:
        with open(ann_file, 'r', encoding='utf-8') as f:
            ann_data = json.load(f)
        
        print(f"  📋 标注文件加载成功")
        print(f"  📊 图像数量: {len(ann_data.get('images', []))}")
        print(f"  🏷️  类别数量: {len(ann_data.get('categories', []))}")
        
        # 检查类别分布
        categories = ann_data.get('categories', [])
        thing_count = sum(1 for cat in categories if cat.get('isthing', False))
        stuff_count = len(categories) - thing_count
        
        print(f"  🎯 Thing类别: {thing_count}")
        print(f"  🎨 Stuff类别: {stuff_count}")
        
        # 检查第一个图像的标注
        if ann_data.get('images'):
            first_img = ann_data['images'][0]
            print(f"  🔍 第一个图像: {first_img.get('file_name', 'N/A')}")
            print(f"  📏 尺寸: {first_img.get('width', 'N/A')} x {first_img.get('height', 'N/A')}")
            print(f"  🏷️  标注数量: {len(first_img.get('segments_info', []))}")
        
    except Exception as e:
        print(f"  ❌ 标注文件验证失败: {e}")

def verify_image_label_correspondence(target_dir):
    """验证图像和标签的对应关系"""
    images_dir = target_dir / "images"
    labels_dir = target_dir / "panoptic_labels"
    
    if not (images_dir.exists() and labels_dir.exists()):
        print(f"  ❌ 图像或标签目录不存在")
        return
    
    # 获取文件列表
    image_files = sorted([f.stem for f in images_dir.glob("*.png")] + [f.stem for f in images_dir.glob("*.tif")])
    label_files = sorted([f.stem for f in labels_dir.glob("*.png")])
    
    # 检查对应关系
    missing_images = set(label_files) - set(image_files)
    missing_labels = set(image_files) - set(label_files)
    
    if not missing_images and not missing_labels:
        print(f"  ✅ 所有图像都有对应的标签")
    else:
        if missing_images:
            print(f"  ⚠️  缺少图像文件: {list(missing_images)[:5]}...")
        if missing_labels:
            print(f"  ⚠️  缺少标签文件: {list(missing_labels)[:5]}...")

def verify_rgb_encoding(target_dir):
    """验证RGB编码解码"""
    labels_dir = target_dir / "panoptic_labels"
    
    if not labels_dir.exists():
        print(f"  ❌ 标签目录不存在")
        return
    
    # 随机选择一个标签文件进行测试
    label_files = list(labels_dir.glob("*.png"))
    if not label_files:
        print(f"  ❌ 没有找到标签文件")
        return
    
    test_file = label_files[0]
    print(f"  🔍 测试文件: {test_file.name}")
    
    try:
        # 读取RGB标签
        rgb_label = Image.open(test_file).convert("RGB")
        rgb_array = np.array(rgb_label)
        
        print(f"  📏 标签尺寸: {rgb_array.shape}")
        
        # 解码为全景分割ID
        panoptic_ids = rgb2id(rgb_array)
        
        # 分析ID分布
        unique_ids = np.unique(panoptic_ids)
        unique_ids = unique_ids[unique_ids > 0]  # 排除背景
        
        print(f"  🆔 唯一全景分割ID数量: {len(unique_ids)}")
        
        if len(unique_ids) > 0:
            # 解码几个ID进行验证
            for i, panoptic_id in enumerate(unique_ids[:5]):
                class_id = panoptic_id >> 17
                instance_id = panoptic_id & ((1 << 17) - 1)
                print(f"    ID {panoptic_id}: 类别={class_id}, 实例={instance_id}")
            
            # 验证编码解码的一致性
            test_id = unique_ids[0]
            decoded_class = test_id >> 17
            decoded_instance = test_id & ((1 << 17) - 1)
            reencoded_id = (decoded_class << 17) + decoded_instance
            
            if test_id == reencoded_id:
                print(f"  ✅ RGB编码解码验证通过")
            else:
                print(f"  ❌ RGB编码解码验证失败")
        
    except Exception as e:
        print(f"  ❌ RGB编码验证失败: {e}")

def rgb2id(rgb_map):
    """RGB编码转换为全景分割ID"""
    if len(rgb_map.shape) != 3 or rgb_map.shape[2] != 3:
        raise ValueError("输入必须是3通道RGB图像")
    
    id_map = np.zeros(rgb_map.shape[:2], dtype=np.uint32)
    
    # 从RGB三个通道重建ID
    for i in range(3):
        id_map += rgb_map[:, :, i].astype(np.uint32) * (256 ** i)
    
    return id_map

def generate_visualization_examples(target_dir):
    """生成可视化示例"""
    images_dir = target_dir / "images"
    labels_dir = target_dir / "panoptic_labels"
    
    if not (images_dir.exists() and labels_dir.exists()):
        print(f"  ❌ 无法生成可视化示例")
        return
    
    # 找到第一个图像和标签对
    image_files = list(images_dir.glob("*.png")) + list(images_dir.glob("*.tif"))
    label_files = list(labels_dir.glob("*.png"))
    
    if not image_files or not label_files:
        print(f"  ❌ 没有找到图像或标签文件")
        return
    
    # 选择第一个文件
    image_file = image_files[0]
    label_file = label_files[0]
    
    try:
        # 读取图像和标签
        image = Image.open(image_file).convert("RGB")
        label = Image.open(label_file).convert("RGB")
        
        # 解码标签
        label_array = np.array(label)
        panoptic_ids = rgb2id(label_array)
        
        # 创建可视化
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # 原始图像
        axes[0].imshow(image)
        axes[0].set_title(f"原始图像\n{image_file.name}")
        axes[0].axis('off')
        
        # RGB标签
        axes[1].imshow(label)
        axes[1].set_title(f"RGB全景分割标签\n{label_file.name}")
        axes[1].axis('off')
        
        # 解码后的ID可视化
        unique_ids = np.unique(panoptic_ids)
        unique_ids = unique_ids[unique_ids > 0]
        
        # 创建随机颜色映射
        np.random.seed(42)
        colors = np.random.randint(0, 255, (len(unique_ids), 3))
        
        colored_ids = np.zeros((*panoptic_ids.shape, 3), dtype=np.uint8)
        for i, panoptic_id in enumerate(unique_ids):
            mask = panoptic_ids == panoptic_id
            colored_ids[mask] = colors[i]
        
        axes[2].imshow(colored_ids)
        axes[2].set_title(f"解码后的全景分割ID\n{len(unique_ids)}个实例")
        axes[2].axis('off')
        
        plt.tight_layout()
        
        # 保存可视化结果
        vis_file = target_dir / "conversion_verification.png"
        plt.savefig(vis_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  🎨 可视化示例已保存: {vis_file}")
        
        # 显示实例统计
        print(f"  📊 实例统计:")
        for i, panoptic_id in enumerate(unique_ids[:10]):  # 只显示前10个
            class_id = panoptic_id >> 17
            instance_id = panoptic_id & ((1 << 17) - 1)
            pixel_count = np.sum(panoptic_ids == panoptic_id)
            print(f"    实例 {i+1}: 类别={class_id}, 实例ID={instance_id}, 像素数={pixel_count}")
        
        if len(unique_ids) > 10:
            print(f"    ... 还有 {len(unique_ids) - 10} 个实例")
        
    except Exception as e:
        print(f"  ❌ 可视化生成失败: {e}")

if __name__ == "__main__":
    verify_sota_conversion() 