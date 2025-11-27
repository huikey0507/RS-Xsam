import os
import numpy as np
import cv2
from PIL import Image
from skimage import measure, draw
from shapely.geometry import Polygon
import json
from tqdm import tqdm
import pycocotools.mask as mask_utils
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import multiprocessing
from functools import partial

classes = [
         'buildings',
            'large-vehicle', 
            'swimming-pool', 
            'helicopter', 
            'bridge',
            'plane', 
            'ship', 
            'soccer-ball-field', 
            'basketball-court',
            'ground-track-field', 
            'small-vehicle', 
            'baseball-diamond',
            'tennis-court', 
            'roundabout', 
            'storage-tank', 
            'harbor',
            'container-crane', 
            'airport', 
            'helipad', 
            'chimney',
            'expressway service area',
            'expressway toll station',
            'dam',
            'golf field',
            'overpass',
            'stadium',
            'train station',
            'vehicle',
            'windmill',
            'bare land',
            'grass',
            'pavement',
            'road',
            'tree',
            'water',
            'agriculture land',
            'forest land',
            'barren land',
            'urban land',
            'background'            # 背景
]


fixed_colors = [
    [222, 31, 7],      # 建筑 - 红色
    [210, 180, 140],   # 大型车辆 - 棕褐色
    [0, 255, 255],     # 游泳池 - 青色
    [255, 255, 0],     # 直升机 - 黄色
    [169, 169, 169],   # 桥梁 - 暗灰色
    [0, 0, 139],       # 飞机 - 深蓝色
    [65, 105, 225],    # 船舶 - 皇家蓝
    [124, 252, 0],     # 足球场 - 草绿色
    [139, 0, 139],     # 篮球场 - 深洋红色
    [255, 140, 0],     # 田径场 - 橙色
    [192, 192, 192],   # 小型车辆 - 银色
    [218, 165, 32],    # 棒球场 - 金菊黄
    [188, 143, 143],   # 网球场 - 玫瑰褐色
    [255, 215, 0],     # 环岛 - 金色
    [128, 128, 0],     # 储罐 - 橄榄色
    [70, 130, 180],    # 港口 - 钢蓝色
    [233, 150, 122],   # 集装箱起重机 - 鲑鱼色
    [175, 238, 238],   # 机场 - 浅青色
    [240, 230, 140],   # 直升机场 - 卡其色
    [128, 0, 128],     # 烟囱 - 紫色
    [255, 192, 203],   # 高速公路服务区 - 粉色
    [250, 128, 114],   # 高速公路收费站 - 珊瑚色
    [32, 178, 170],    # 水坝 - 浅海色
    [154, 205, 50],    # 高尔夫球场 - 黄绿色
    [25, 25, 112],     # 立交桥 - 午夜蓝
    [138, 43, 226],    # 体育场 - 蓝紫色
    [160, 82, 45],     # 火车站 - 赭色
    [220, 20, 60],     # 车辆 - 猩红色
    [176, 196, 222],    # 风车 - 浅钢蓝色
    [128, 0, 0],       # 裸地 - 深红色
    [0, 255, 36],      # 草地 - 绿色
    [148, 148, 148],   # 人行道 - 灰色
    [255, 255, 255],   # 道路 - 白色
    [34, 97, 38],      # 树木 - 深绿色
    [0, 69, 255],      # 水体 - 蓝色
    [75, 181, 73],     # 农田 - 浅绿色
    [46, 139, 87],     # 林地 - 海绿色
    [165, 42, 42],     # 荒地 - 棕色
    [255, 0, 255],     # 城市用地 - 洋红色 
    [0, 0, 0],         # 背景 - 黑色
]

def id2rgb(id_map):
    if isinstance(id_map, np.ndarray):
        id_map_copy = id_map.copy()
        rgb_shape = tuple(list(id_map.shape) + [3])
        rgb_map = np.zeros(rgb_shape, dtype=np.uint8)
        for i in range(3):
            rgb_map[..., i] = id_map_copy % 256
            id_map_copy //= 256
        return rgb_map
    color = []
    for _ in range(3):
        color.append(id_map % 256)
        id_map //= 256
    return color



def arrange_contours(contours):
    """
    按面积对轮廓进行排序
    """
    poly_areas = []
    
    for contour in contours:
        p_area = Polygon(contour).area
        poly_areas.append(p_area)

    indexes = np.argsort(poly_areas)
    
    poly_areas_correct = []
    for index in indexes:
        poly_areas_correct.append(contours[index])
        
    return poly_areas_correct

def semantic2panoptic_bit_encoding(semantic_pred,
                                 stuff_classes = [29,30,31,32,33,34,35,36,37,38],
                                 thing_classes =[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28],
                                 area_thresh=10, 
                                 show_classes=False,
                                 global_instance_counter=None):
    """
    将语义分割转换为全景分割，使用位移编码
    object_id = (class_id << 17) + global_instance_id
    
    Args:
        global_instance_counter: 全局实例计数器字典，格式为 {class_id: current_count}
    """
    if global_instance_counter is None:
        global_instance_counter = {class_id: 0 for class_id in thing_classes}
    
    height, width = semantic_pred.shape

    length_total_classes = len(stuff_classes)+len(thing_classes)
    
    # 初始化全景分割结果 - 使用int32以支持大数值
    panoptic_pred = np.zeros((height, width, length_total_classes), dtype='int32')
    
    # 统计当前图像中存在的类别
    unique_classes = np.unique(semantic_pred)
    #print(unique_classes)
    #if '39' in 
    
    
    # 添加当前图像实例统计字典
    current_image_stats = {}
    current_image_total = 0
    segments_info = []
    
    # 处理stuff类别（材质类）- 使用位移编码但instance_id为0
    for stuff_class in stuff_classes:
        if stuff_class in unique_classes:
            # stuff类别使用位移编码：class_id << 17 + 0
            object_id = stuff_class << 17  # instance_id = 0
            class_mask = semantic_pred == stuff_class
            panoptic_pred[:, :, stuff_class] = np.where(class_mask, object_id, 0)

            if np.any(class_mask):
                rle = mask_utils.encode(np.asfortranarray(class_mask.astype(np.uint8)))
                area = int(mask_utils.area(rle))
                bbox = mask_utils.toBbox(rle).tolist()
                segments_info.append({
                    "id": int(object_id),
                    "category_id": int(stuff_class),
                    "iscrowd": 0,
                    "area": area,
                    "bbox": bbox
                })
            
            if show_classes:
                pixel_count = np.sum(panoptic_pred[:, :, stuff_class] > 0)
                print(f"Stuff类别 {stuff_class}: {pixel_count} 像素, object_id = {object_id}")
                print(f"    二进制: {bin(object_id)}")
                print(f"    验证解码: 类别={object_id >> 17}, 实例={object_id & ((1 << 17) - 1)}")
    
    # 处理thing类别（实例类）
    for thing_class in thing_classes:
        # 首先检查该类别是否在当前图像中存在
        if thing_class not in unique_classes:
            current_image_stats[thing_class] = 0  # 记录为0个实例
            continue
            
        
        # 寻找轮廓 - 使用OpenCV来更好地处理边界情况
        binary_mask = np.where(semantic_pred == thing_class, 1, 0).astype(np.uint8)
        
        # 使用OpenCV的findContours，它能更好地处理边界点
        contours_cv, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 将OpenCV轮廓格式转换为与原代码兼容的格式
        contours = []
        for contour_cv in contours_cv:
            # OpenCV轮廓格式: (N, 1, 2) -> 转换为 (N, 2)
            contour_points = contour_cv.squeeze()
            if contour_points.ndim == 1:  # 处理单点情况
                contour_points = contour_points.reshape(1, -1)
            # 转换坐标顺序: OpenCV是(x,y), 我们需要(y,x)
            contour_points = contour_points[:, [1, 0]]  # 交换x,y坐标
            contours.append(contour_points)
        # Filter contours that cannot form a valid polygon
        contours = [c for c in contours if len(c) >= 3]

        if len(contours) == 0:
            current_image_stats[thing_class] = 0
            continue
            
        contours = arrange_contours(contours)
        
        # 创建类别图像
        class_img = np.zeros((height, width), dtype='int32')
        current_class_instances = 0  # 当前图像中该类别的实例数
        
        # 遍历每个轮廓
        for contour in contours:
            if len(contour) > 3 and Polygon(contour).area > area_thresh:
                polygon = np.asarray(contour)
                vertex_row_coords, vertex_col_coords = polygon.T
                
                # 确保坐标在图像范围内
                vertex_row_coords = np.clip(vertex_row_coords, 0, height-1)
                vertex_col_coords = np.clip(vertex_col_coords, 0, width-1)
                
                fill_row_coords, fill_col_coords = draw.polygon(vertex_row_coords, 
                                                              vertex_col_coords, 
                                                              (height, width))
                
                # 使用全局实例ID：递增全局计数器
                global_instance_counter[thing_class] += 1
                global_instance_id = global_instance_counter[thing_class]
                
                # 使用位移编码：class_id << 17 + global_instance_id
                object_id = (thing_class << 17) + global_instance_id
                class_img[fill_row_coords, fill_col_coords] = object_id
                
                current_class_instances += 1
                
                instance_mask = np.zeros((height, width), dtype=np.uint8)
                instance_mask[fill_row_coords, fill_col_coords] = 1
                rle = mask_utils.encode(np.asfortranarray(instance_mask))
                area = int(mask_utils.area(rle))
                bbox = mask_utils.toBbox(rle).tolist()
                segments_info.append({
                    "id": int(object_id),
                    "category_id": int(thing_class),
                    "iscrowd": 0,
                    "area": area,
                    "bbox": bbox
                })
                
                if show_classes:
                    print(f"  thing类别 {thing_class}, 全局实例 {global_instance_id}: object_id = {object_id}")
                    print(f"    二进制: {bin(object_id)}")
                    print(f"    验证解码: 类别={object_id >> 17}, 实例={object_id & ((1 << 17) - 1)}")
        
        # 记录该类别在当前图像中的实例数量
        current_image_stats[thing_class] = current_class_instances
        current_image_total += current_class_instances
        
        
        panoptic_pred[:, :, thing_class] = class_img
        
        # 显示类别结果
        if show_classes and np.any(panoptic_pred[:, :, thing_class] > 0):
            pixel_count = np.sum(panoptic_pred[:, :, thing_class] > 0)
            print(f"Thing类别 {thing_class}: {current_class_instances} 个实例, {pixel_count} 像素")
    
    # 打印当前图像实例统计结果
    if show_classes:
        print(f"\n=== 当前图像Things类别实例统计 ===")
        print(f"{'类别ID':>8} {'当前图像':>10} {'全局累计':>10}")
        print("-" * 30)
        for class_id in sorted(current_image_stats.keys()):
            if current_image_stats[class_id] > 0:  # 只显示有实例的类别
                print(f"{class_id:>8d} {current_image_stats[class_id]:>10d} {global_instance_counter[class_id]:>10d}")
        print("-" * 30)
        print(f"{'本图总计':>8} {current_image_total:>10d}")
    
    # 返回结果、当前图像统计和更新后的全局计数器
    return panoptic_pred, current_image_stats, current_image_total, global_instance_counter, segments_info

def decode_panoptic_id(panoptic_id):
    """
    解码全景分割ID
    
    Args:
        panoptic_id: 编码的全景分割ID
        
    Returns:
        class_id: 类别ID
        instance_id: 实例ID (0表示stuff类别)
    """
    # 统一使用位移解码
    class_id = panoptic_id >> 17  # 右移17位获取类别ID
    instance_id = panoptic_id & ((1 << 17) - 1)  # 与操作获取低17位实例ID
    return class_id, instance_id

def encode_panoptic_id(class_id, instance_id=0):
    """
    编码全景分割ID
    
    Args:
        class_id: 类别ID
        instance_id: 实例ID (stuff类别为0)
        
    Returns:
        panoptic_id: 编码后的ID
    """
    # 统一使用位移编码
    return (class_id << 17) + instance_id

def analyze_panoptic_result(panoptic_image):
    """
    分析全景分割结果
    """
    # 合并所有通道得到最终结果
    if len(panoptic_image.shape) == 3:
        final_result = np.max(panoptic_image, axis=2)
    else:
        final_result = panoptic_image
    
    unique_ids = np.unique(final_result)
    unique_ids = unique_ids[unique_ids > 0]  # 排除背景
    
    print("\n全景分割结果分析:")
    print("-" * 60)
    print(f"{'ID':>10} {'类别':>6} {'实例':>6} {'像素数':>8} {'十六进制':>12}")
    print("-" * 60)
    
    class_stats = {}
    
    for panoptic_id in sorted(unique_ids):
        class_id, instance_id = decode_panoptic_id(panoptic_id)
        pixel_count = np.sum(final_result == panoptic_id)
        
        # 统计每个类别的实例数
        if class_id not in class_stats:
            class_stats[class_id] = {'instances': 0, 'pixels': 0}
        
        if instance_id > 0:
            class_stats[class_id]['instances'] += 1
        class_stats[class_id]['pixels'] += pixel_count
        
        print(f"{panoptic_id:>10d} {class_id:>6d} {instance_id:>6d} {pixel_count:>8d} {hex(panoptic_id):>12s}")
    
    print("\n类别统计:")
    print("-" * 40)
    print(f"{'类别ID':>6} {'实例数':>8} {'总像素':>10}")
    print("-" * 40)
    
    for class_id, stats in sorted(class_stats.items()):
        print(f"{class_id:>6d} {stats['instances']:>8d} {stats['pixels']:>10d}")

def visualize_panoptic_with_colors(panoptic_result, class_json_path=None):
    """
    可视化全景分割结果，不同实例用不同颜色
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    
    # 合并所有通道
    final_result = np.max(panoptic_result, axis=2)
    
    # 创建颜色映射
    unique_ids = np.unique(final_result)
    unique_ids = unique_ids[unique_ids > 0]
    
    # 为每个实例分配颜色
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_ids)))
    color_map = {0: [0, 0, 0]}  # 背景为黑色
    
    for i, uid in enumerate(unique_ids):
        color_map[uid] = colors[i][:3]
    
    # 创建RGB图像
    height, width = final_result.shape
    rgb_image = np.zeros((height, width, 3))
    
    for uid, color in color_map.items():
        mask = final_result == uid
        rgb_image[mask] = color
    
    plt.figure(figsize=(12, 8))
    plt.imshow(rgb_image)
    plt.title('全景分割结果 (不同颜色表示不同实例)')
    plt.axis('off')
    
    # 添加图例
    legend_elements = []
    for uid in unique_ids[:10]:  # 只显示前10个实例
        class_id, instance_id = decode_panoptic_id(uid)
        if instance_id > 0:
            label = f'类别{class_id}_实例{instance_id}'
        else:
            label = f'类别{class_id}'
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=color_map[uid], label=label))
    
    plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()

# 测试编码解码函数
def test_encoding():
    """
    测试编码解码功能
    """
    print("测试编码解码功能:")
    print("-" * 30)
    
    test_cases = [
        (8, 1),   # 类别8，实例1
        (12, 5),  # 类别12，实例5
        (39, 10), # 类别39，实例10
        (0, 0),   # stuff类别
        (5, 0),   # stuff类别
    ]
    
    for class_id, instance_id in test_cases:
        encoded = encode_panoptic_id(class_id, instance_id)
        decoded_class, decoded_instance = decode_panoptic_id(encoded)
        
        print(f"原始: 类别={class_id}, 实例={instance_id}")
        print(f"编码: {encoded} (二进制: {bin(encoded)})")
        print(f"解码: 类别={decoded_class}, 实例={decoded_instance}")
        print(f"正确: {class_id == decoded_class and instance_id == decoded_instance}")
        print("-" * 30)


def rgb2id(rgb_map):
    """
    将RGB编码的图像转换回ID格式
    
    Args:
        rgb_map: RGB编码的图像 (H, W, 3)
        
    Returns:
        id_map: 解码后的ID图像 (H, W)
    """
    if len(rgb_map.shape) != 3 or rgb_map.shape[2] != 3:
        raise ValueError("输入必须是3通道RGB图像")
    
    id_map = np.zeros(rgb_map.shape[:2], dtype=np.uint32)
    
    # 从RGB三个通道重建ID
    for i in range(3):
        id_map += rgb_map[:, :, i].astype(np.uint32) * (256 ** i)
    
    return id_map

def load_panoptic_rgb_pil(rgb_path):
    """
    使用PIL从RGB格式的全景分割文件中加载并解码
    
    Args:
        rgb_path: RGB格式的全景分割文件路径
        
    Returns:
        panoptic_ids: 解码后的全景分割ID图像
    """
    # 使用PIL读取RGB图像
    pil_image = Image.open(rgb_path)
    
    # 确保是RGB模式
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')
    
    # 转换为numpy数组
    rgb_array = np.array(pil_image)
    
    # 解码为ID图像
    id_image = rgb2id(rgb_array)
    
    return id_image

def create_coco_annotation_from_mask(mask_array, category_id, instance_id, image_id):
    """
    从mask数组创建COCO格式的标注
    """
    # 确保mask是二值的
    binary_mask = mask_array.astype(np.uint8)
    
    # 编码为RLE格式
    rle = mask_utils.encode(np.asfortranarray(binary_mask))
    
    # 计算面积和边界框
    area = int(mask_utils.area(rle))
    bbox = mask_utils.toBbox(rle).tolist()
    
    # 生成segment_id
    segment_id = (category_id << 17) + instance_id
    
    return {
        "id": int(segment_id),
        "category_id": int(category_id),
        "iscrowd": 0,
        "area": area,
        "bbox": bbox,
        "image_id": image_id,
        "segmentation": rle
    }

def create_coco_categories():
    """
    创建COCO格式的类别信息
    """
    class_list = classes
    
    stuff_classes = [29,30,31,32,33,34,35,36,37,38]
    thing_classes =[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]
    
    categories = []
    
    for idx, class_name in enumerate(class_list):
        if idx == 39:  # 不添加背景类别到json
            continue
        if idx in stuff_classes:
            supercategory = "stuff"
        elif idx in thing_classes:
            supercategory = "thing"
        else:
            supercategory = "other"
            
        categories.append({
            "id": idx,
            "name": class_name,
            "supercategory": supercategory,
            "isthing": 1 if idx in thing_classes else 0
        })
    
    return categories

def create_panoptic_visualization(panoptic_final, fixed_colors, class_list):
    """
    使用预定义颜色创建全景分割可视化
    
    Args:
        panoptic_final: 全景分割结果 (H, W)
        fixed_colors: 预定义的类别颜色列表 [[R,G,B], ...]
        class_list: 类别名称列表
        
    Returns:
        colored_vis: RGB格式的可视化图像 (H, W, 3)
    """
    height, width = panoptic_final.shape
    colored_vis = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 获取所有唯一的segment ID
    unique_ids = np.unique(panoptic_final)
    
    for unique_id in unique_ids:
        if unique_id == 0:  # 跳过背景
            continue
            
        # 解码得到类别ID和实例ID
        class_id = unique_id >> 17
        instance_id = unique_id & ((1 << 17) - 1)
        
        # 确保类别ID在有效范围内
        if class_id < len(fixed_colors):
            base_color = np.array(fixed_colors[class_id])
            
            # 为不同实例添加轻微的颜色变化
            if instance_id > 0:  # thing类别
                # 为每个实例添加轻微的颜色偏移
                color_offset = (instance_id * 15) % 50 - 25  # -25到+25的偏移
                modified_color = np.clip(base_color + color_offset, 0, 255)
            else:  # stuff类别
                modified_color = base_color
            
            # 应用颜色到mask区域
            mask = (panoptic_final == unique_id)
            colored_vis[mask] = modified_color
    
    return colored_vis

def create_legend_image(fixed_colors, class_list, stuff_classes, thing_classes):
    """
    创建颜色图例
    
    Args:
        fixed_colors: 预定义颜色列表
        class_list: 类别名称列表
        stuff_classes: stuff类别ID列表
        thing_classes: thing类别ID列表
        
    Returns:
        legend_img: 图例图像
    """
    fig, ax = plt.subplots(figsize=(12, len(class_list) * 0.3))
    
    y_pos = 0
    for i, class_name in enumerate(class_list):
        if i < len(fixed_colors):
            color = np.array(fixed_colors[i]) / 255.0  # 转换为matplotlib颜色格式
            
            # 添加颜色块
            rect = patches.Rectangle((0, y_pos), 1, 0.8, 
                                   facecolor=color, edgecolor='black', linewidth=0.5)
            ax.add_patch(rect)
            
            # 添加类别标签
            category_type = "Thing" if i in thing_classes else "Stuff" if i in stuff_classes else "Other"
            label_text = f"ID {i:2d}: {class_name} ({category_type})"
            ax.text(1.1, y_pos + 0.4, label_text, va='center', fontsize=8)
            
            y_pos += 1
    
    ax.set_xlim(0, 8)
    ax.set_ylim(0, len(class_list))
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('LandCover Panoptic Segmentation Color Legend', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    return fig

def count_instances_in_file(filepath, thing_classes, area_thresh):
    """Pass 1: Count instances for each thing class in a single file."""
    try:
        semantic_label = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if semantic_label is None:
            print(f"Warning: Could not read {filepath}, skipping.")
            return None
        
        instance_counts = {class_id: 0 for class_id in thing_classes}
        unique_classes = np.unique(semantic_label)

        for thing_class in thing_classes:
            if thing_class not in unique_classes:
                continue

            binary_mask = np.where(semantic_label == thing_class, 1, 0).astype(np.uint8)
            
            # 使用OpenCV的findContours，它能更好地处理边界点
            contours_cv, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 将OpenCV轮廓格式转换为与原代码兼容的格式
            contours = []
            for contour_cv in contours_cv:
                # OpenCV轮廓格式: (N, 1, 2) -> 转换为 (N, 2)
                contour_points = contour_cv.squeeze()
                if contour_points.ndim == 1:  # 处理单点情况
                    contour_points = contour_points.reshape(1, -1)
                # 转换坐标顺序: OpenCV是(x,y), 我们需要(y,x)
                contour_points = contour_points[:, [1, 0]]  # 交换x,y坐标
                contours.append(contour_points)

            if not contours:
                continue
            
            count = 0
            for contour in contours:
                if len(contour) > 3 and Polygon(contour).area > area_thresh:
                    count += 1
            instance_counts[thing_class] = count
            
        return instance_counts
    except Exception as e:
        print(f"Error counting instances in {filepath}: {e}")
        return {class_id: 0 for class_id in thing_classes}

def process_file_worker(args, class_list, fixed_colors):
    """Pass 2: Process a single file with a pre-calculated starting instance counter."""
    (filepath, image_id, filename, stuff_classes, thing_classes, area_thresh, starting_instance_counter, output_folder) = args

    #try:
    semantic_label = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    if semantic_label is None:
        return None

    height, width = semantic_label.shape
    image_info = {
        "id": image_id,
        "width": int(width),
        "height": int(height),
        "file_name": filename
    }

    panoptic_result, current_stats, current_total, _, segments_info = semantic2panoptic_bit_encoding(
        semantic_pred=semantic_label,
        stuff_classes=stuff_classes,
        thing_classes=thing_classes,
        area_thresh=area_thresh,
        show_classes=False,
        global_instance_counter=starting_instance_counter.copy()
    )

    panoptic_final = np.max(panoptic_result, axis=2)
    
    annotation_info = {"image_id": image_id, "file_name": filename, "segments_info": segments_info}

    # Save output files
    rgb_panoptic = id2rgb(panoptic_final)
    output_path_rgb = os.path.join(output_folder, "panoptic_rgb_ids", filename.replace('.tif', '.png'))
    Image.fromarray(rgb_panoptic, mode='RGB').save(output_path_rgb)

    output_path_id = os.path.join(output_folder, "panoptic_seg_ids", filename.replace('.tif', '.png'))
    Image.fromarray(panoptic_final.astype(np.uint32), mode='I').save(output_path_id)

    colored_vis = create_panoptic_visualization(panoptic_final, fixed_colors, class_list)
    output_path_color = os.path.join(output_folder, "panoptic_colored_cls", filename.replace('.tif', '.png'))
    Image.fromarray(colored_vis).save(output_path_color)

    return image_info, annotation_info, current_stats, current_total

    # except Exception as e:
    #     print(f"Error processing file {filepath}: {e}")
    #     return None

def convert_semantic_to_panoptic_with_json(input_folder, output_folder):
    """
    批量处理语义分割标签，转换为全景分割标签，并生成COCO格式JSON
    """
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(os.path.join(output_folder, "panoptic_colored_cls"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "panoptic_rgb_ids"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "panoptic_seg_ids"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "annotations"), exist_ok=True)
    
    # 加载类别定义
    class_list = classes
    
    print(f"总共有 {len(class_list)} 个类别")

    stuff_classes = [29,30,31,32,33,34,35,36,37,38]
    thing_classes =[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]
    
    # 初始化COCO数据结构
    coco_data = {
        "categories": create_coco_categories(),
        "info": {
            "description": "RS Panoptic Segmentation Dataset",
            "version": "1.0",
            "year": 2025,
            "contributor": " ",
            "date_created": "2025"
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        
    }
    
    files = sorted([f for f in os.listdir(input_folder) if f.endswith('.png') or f.endswith('.tif')])
    filepaths = [os.path.join(input_folder, f) for f in files]
    
    print(f"开始批量转换，共 {len(files)} 张图像...")
    
    # --- Pass 1: Count instances in parallel ---
    print("Pass 1/2: Counting instances across all images...")
    area_thresh = 2
    pool = multiprocessing.Pool(multiprocessing.cpu_count())
    
    count_func = partial(count_instances_in_file, thing_classes=thing_classes, area_thresh=area_thresh)
    
    instance_counts_per_file = list(tqdm(pool.imap(count_func, filepaths), total=len(filepaths), desc="Counting Instances"))
    pool.close()
    pool.join()
    
    # --- Intermediate Step: Calculate starting counters ---
    print("Calculating starting instance IDs for each image...")
    global_instance_counter = {class_id: 0 for class_id in thing_classes}
    job_args = []
    for i, (filepath, filename) in enumerate(zip(filepaths, files)):
        # The starting counter for this image is the current state of the global counter
        job_args.append((filepath, i + 1, filename, stuff_classes, thing_classes, area_thresh, global_instance_counter.copy(), output_folder))
        
        # Update the global counter for the next image
        file_counts = instance_counts_per_file[i]
        if file_counts:
            for class_id, count in file_counts.items():
                global_instance_counter[class_id] += count

    # --- Pass 2: Process files in parallel ---
    print("Pass 2/2: Processing images and generating annotations...")
    pool = multiprocessing.Pool(multiprocessing.cpu_count())
    
    worker_func = partial(process_file_worker, class_list=class_list, fixed_colors=fixed_colors)
    
    results = list(tqdm(pool.imap(worker_func, job_args), total=len(job_args), desc="Processing Images"))
    
    pool.close()
    pool.join()
    
    # --- Final Step: Aggregate results ---
    print("Aggregating results...")
    total_stats = {class_id: 0 for class_id in thing_classes}
    dataset_total_instances = 0
    
    coco_data["images"] = [r[0] for r in results if r]
    coco_data["annotations"] = [r[1] for r in results if r]
    
    for result in results:
        if result:
            _, _, current_stats, current_total = result
            dataset_total_instances += current_total
            for class_id, count in current_stats.items():
                total_stats[class_id] += count

    # 在处理完所有图像后，生成颜色图例
    legend_fig = create_legend_image(fixed_colors, class_list, stuff_classes, thing_classes)
    legend_path = os.path.join(output_folder, "color_legend.png")
    legend_fig.savefig(legend_path, dpi=300, bbox_inches='tight')
    plt.close(legend_fig)
    
    print(f"  - 颜色图例: {legend_path}")
    
    # 保存COCO格式JSON文件
    json_output_path = os.path.join(output_folder, "annotations", "panoptic_annotations.json")
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nCOCO格式标注已保存到: {json_output_path}")
    
    # 输出最终统计结果
    print(f"\n{'='*80}")
    print(f"数据集全局实例统计报告")
    print(f"{'='*80}")
    print(f"分析图像数量: {len(results)}")
    print(f"总实例数量: {dataset_total_instances}")
    print(f"生成的文件:")
    print(f"  - COCO JSON标注: {json_output_path}")
    print(f"  - RGB编码图像: {output_folder}/panoptic_rgb_ids/")
    print(f"  - 原始ID图像: {output_folder}/panoptic_seg_ids/")
    print(f"  - 类别颜色可视化: {output_folder}/panoptic_colored_cls/")
    
    return total_stats, global_instance_counter, coco_data

# 在主函数中添加新的调用
if __name__ == "__main__":
    # 使用全局实例ID进行批量处理，并生成COCO格式JSON
    input_folder = "/mnt_llm_A100_V1/pxy/data/sota_pred_pano/merged_dense_gt_id"  # 语义分割标签文件夹
    output_folder = "train/SOTA/gt_remap_panoptic_coco"  # 全景分割标签输出文件夹
    
    print("开始全局实例ID批量转换并生成COCO格式标注...")
    total_stats, final_counter, coco_data = convert_semantic_to_panoptic_with_json(
        input_folder, output_folder
    )
    print("全局实例ID批量转换完成！")