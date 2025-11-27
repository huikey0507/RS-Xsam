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

fixed_colors = [
    [0, 0, 0],         
    [128, 0, 0],       
    [0, 255, 36],      
    [148, 148, 148],   
    [255, 255, 255],   
    [34, 97, 38],      
    [0, 69, 255],      
    [75, 181, 73],     
    [222, 31, 7],      
    [46, 139, 87],     
    [165, 42, 42],     
    [255, 0, 255],     
    [210, 180, 140],   
    [0, 255, 255],     
    [255, 255, 0],     
    [169, 169, 169],   
    [0, 0, 139],       
    [65, 105, 225],    
    [124, 252, 0],     
    [139, 0, 139],     
    [255, 140, 0],     
    [192, 192, 192],   
    [218, 165, 32],    
    [188, 143, 143],   
    [255, 215, 0],     
    [128, 128, 0],     
    [70, 130, 180],    
    [233, 150, 122],   
    [175, 238, 238],   
    [240, 230, 140],   
    [128, 0, 128],     
    [255, 192, 203],   
    [250, 128, 114],   
    [32, 178, 170],    
    [154, 205, 50],    
    [25, 25, 112],     
    [138, 43, 226],    
    [160, 82, 45],     
    [220, 20, 60],     
    [176, 196, 222]    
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
   
    poly_areas = []
    
    for contour in contours:
        p_area = Polygon(contour).area
        poly_areas.append(p_area)

    indexes = np.argsort(poly_areas)
    
    poly_areas_correct = []
    for index in sorted(indexes):
        poly_areas_correct.append(contours[index])
        
    return poly_areas_correct

def semantic2panoptic_bit_encoding(semantic_pred,
                                 stuff_classes = [29,30,31,32,33,34,35,36,37,38,39],
                                 thing_classes =[0,1,2,3,4,5,6,7,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28],
                                 area_thresh=10, 
                                 show_classes=False,
                                 global_instance_counter=None):

    if global_instance_counter is None:
        global_instance_counter = {class_id: 0 for class_id in thing_classes}
    
    height, width = semantic_pred.shape
    
 
    panoptic_pred = np.zeros((height, width, 40), dtype='int32')
    

    unique_classes = np.unique(semantic_pred)
    
    
    # 
    current_image_stats = {}
    current_image_total = 0

    for stuff_class in stuff_classes:
        if stuff_class in unique_classes:
            
            object_id = stuff_class << 17  # instance_id = 0
            panoptic_pred[:, :, stuff_class] = np.where(semantic_pred == stuff_class, object_id, 0)
            
            if show_classes:
                pixel_count = np.sum(panoptic_pred[:, :, stuff_class] > 0)
                print(f"Stuff class {stuff_class}: {pixel_count} pixels, object_id = {object_id}")
                print(f"    binary: {bin(object_id)}")
                print(f"    verify decode: class={object_id >> 17}, instance={object_id & ((1 << 17) - 1)}")
    
    # 
    for thing_class in thing_classes:
        # 
        if thing_class not in unique_classes:
            current_image_stats[thing_class] = 0  # 
            continue
            
        
        # 
        binary_mask = np.where(semantic_pred == thing_class, 1, 0).astype(np.uint8)
        contours = measure.find_contours(binary_mask, 0.5, positive_orientation='low')
        
        if len(contours) == 0:
            current_image_stats[thing_class] = 0
            continue
            
        contours = arrange_contours(contours)
        
      
        class_img = np.zeros((height, width), dtype='int32')
        current_class_instances = 0  # 
        
     
        for contour in contours:
            if len(contour) > 3 and Polygon(contour).area > area_thresh:
                polygon = np.asarray(contour)
                vertex_row_coords, vertex_col_coords = polygon.T
                
               
                vertex_row_coords = np.clip(vertex_row_coords, 0, height-1)
                vertex_col_coords = np.clip(vertex_col_coords, 0, width-1)
                
                fill_row_coords, fill_col_coords = draw.polygon(vertex_row_coords, 
                                                              vertex_col_coords, 
                                                              (height, width))
                
             
                global_instance_counter[thing_class] += 1
                global_instance_id = global_instance_counter[thing_class]
                
           
                object_id = (thing_class << 17) + global_instance_id
                class_img[fill_row_coords, fill_col_coords] = object_id
                
                current_class_instances += 1
                
                if show_classes:
                    print(f"  thing class {thing_class}, global instance {global_instance_id}: object_id = {object_id}")
                    print(f"    binary: {bin(object_id)}")
                    print(f"    verify decode: class={object_id >> 17}, instance={object_id & ((1 << 17) - 1)}")
        
        
        current_image_stats[thing_class] = current_class_instances
        current_image_total += current_class_instances
        
        
        panoptic_pred[:, :, thing_class] = class_img
        
   
        if show_classes and np.any(panoptic_pred[:, :, thing_class] > 0):
            pixel_count = np.sum(panoptic_pred[:, :, thing_class] > 0)
            print(f"Thing class {thing_class}: {current_class_instances} instances, {pixel_count} pixels")
    
    #
    if show_classes:
        print(f"\n=== current image things class instance statistics ===")
        print(f"{'class ID':>8} {'current image':>10} {'global cumulative':>10}")
        print("-" * 30)
        for class_id in sorted(current_image_stats.keys()):
            if current_image_stats[class_id] > 0: 
                print(f"{class_id:>8d} {current_image_stats[class_id]:>10d} {global_instance_counter[class_id]:>10d}")
        print("-" * 30)
        print(f"{'total':>8} {current_image_total:>10d}")
    
  
    return panoptic_pred, current_image_stats, current_image_total, global_instance_counter

def decode_panoptic_id(panoptic_id):
   
   
    class_id = panoptic_id >> 17 
    instance_id = panoptic_id & ((1 << 17) - 1) 
    return class_id, instance_id

def encode_panoptic_id(class_id, instance_id=0):

    return (class_id << 17) + instance_id

def analyze_panoptic_result(panoptic_image):
  
   
    if len(panoptic_image.shape) == 3:
        final_result = np.max(panoptic_image, axis=2)
    else:
        final_result = panoptic_image
    
    unique_ids = np.unique(final_result)
    unique_ids = unique_ids[unique_ids > 0] 
    
    print("\npanoptic segmentation result analysis:")
    print("-" * 60)
    print(f"{'ID':>10} {'class':>6} {'instance':>6} {'pixels':>8} {'hex':>12}")
    print("-" * 60)
    
    class_stats = {}
    
    for panoptic_id in sorted(unique_ids):
        class_id, instance_id = decode_panoptic_id(panoptic_id)
        pixel_count = np.sum(final_result == panoptic_id)
        
       
        if class_id not in class_stats:
            class_stats[class_id] = {'instances': 0, 'pixels': 0}
        
        if instance_id > 0:
            class_stats[class_id]['instances'] += 1
        class_stats[class_id]['pixels'] += pixel_count
        
        print(f"{panoptic_id:>10d} {class_id:>6d} {instance_id:>6d} {pixel_count:>8d} {hex(panoptic_id):>12s}")
    
    print("\nclass statistics:")
    print("-" * 40)
    print(f"{'class ID':>6} {'instances':>8} {'total pixels':>10}")
    print("-" * 40)
    
    for class_id, stats in sorted(class_stats.items()):
        print(f"{class_id:>6d} {stats['instances']:>8d} {stats['pixels']:>10d}")

def visualize_panoptic_with_colors(panoptic_result, class_json_path=None):
    """
    visualize panoptic segmentation result, different instances use different colors
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    
   
    final_result = np.max(panoptic_result, axis=2)
    
   
    unique_ids = np.unique(final_result)
    unique_ids = unique_ids[unique_ids > 0]
    
   
    colors = plt.cm.tab20(np.linspace(0, 1, len(unique_ids)))
    color_map = {0: [0, 0, 0]} 
    
    for i, uid in enumerate(unique_ids):
        color_map[uid] = colors[i][:3]
    
   
    height, width = final_result.shape
    rgb_image = np.zeros((height, width, 3))
    
    for uid, color in color_map.items():
        mask = final_result == uid
        rgb_image[mask] = color
    
    plt.figure(figsize=(12, 8))
    plt.imshow(rgb_image)
    plt.title('panoptic segmentation result (different colors represent different instances)')
    plt.axis('off')
    
    #
    legend_elements = []
    for uid in unique_ids[:10]:  
        class_id, instance_id = decode_panoptic_id(uid)
        if instance_id > 0:
            label = f'class{class_id}_instance{instance_id}'
        else:
            label = f'class{class_id}'
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=color_map[uid], label=label))
    
    plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()


def convert_semantic_to_panoptic_batch_global(input_folder, output_folder, class_json_path):
  
   
    os.makedirs(output_folder, exist_ok=True)
    
   
    with open(class_json_path, 'r', encoding='utf-8') as f:
        class_list = json.load(f)
    
    print(f"total {len(class_list)} classes")
    
    stuff_classes = [29,30,31,32,33,34,35,36,37,38,39]
    thing_classes =[0,1,2,3,4,5,6,7,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]
   
    global_instance_counter = {class_id: 0 for class_id in thing_classes}
    
   
    total_stats = {class_id: 0 for class_id in thing_classes}
    image_count = 0
    dataset_total_instances = 0
    
   
    files = [f for f in os.listdir(input_folder) if f.endswith('.png') or f.endswith('.tif')]
    files.sort()
    
    print(f"start batch conversion, total {len(files)} images...")
    
    for filename in tqdm(files, desc="convert semantic to panoptic"):
       
        input_path = os.path.join(input_folder, filename)
        semantic_label = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        
        if semantic_label is None:
            print(f"cannot read file: {input_path}")
            continue
        
       
        panoptic_result, current_stats, current_total, global_instance_counter = semantic2panoptic_bit_encoding(
            semantic_pred=semantic_label,
            stuff_classes=stuff_classes,
            thing_classes=thing_classes,
            area_thresh=10,
            show_classes=True,
            global_instance_counter=global_instance_counter
        )
        
       
        for class_id, count in current_stats.items():
            total_stats[class_id] += count
        
        dataset_total_instances += current_total
        image_count += 1
        
       
        panoptic_final = np.max(panoptic_result, axis=2)
        
       
        rgb_panoptic = id2rgb(panoptic_final)
        
       
        output_path = os.path.join(output_folder, filename)
        
        
        if not output_path.endswith('.png'):
            output_path = output_path.replace('.tif', '.png')
        
       
        pil_image = Image.fromarray(rgb_panoptic, mode='RGB')
        pil_image.save(output_path)
        
       
        colored_output_path = os.path.join(output_folder, "panoptic_colored_cls", filename)
        if not colored_output_path.endswith('.png'):
            colored_output_path = colored_output_path.replace('.tif', '.png')
        
    
        colored_vis = create_panoptic_visualization(panoptic_final, fixed_colors, class_list)
        Image.fromarray(colored_vis).save(colored_output_path)
    
    legend_fig = create_legend_image(fixed_colors, class_list, stuff_classes, thing_classes)
    legend_path = os.path.join(output_folder, "color_legend.png")
    legend_fig.savefig(legend_path, dpi=300, bbox_inches='tight')
    plt.close(legend_fig)
    
    print(f"  - color legend: {legend_path}")
    
   
    print(f"\n{'='*80}")
    print(f"dataset global instance statistics report")
    print(f"{'='*80}")
    print(f"analyzed images: {image_count}")
    print(f"{'='*80}")
    print(f"{'class ID':>8} {'class name':>20} {'instances total':>10} {'global max ID':>12} {'average/image':>10}")
    print("-" * 80)
    
    for class_id in sorted(total_stats.keys()):
        if total_stats[class_id] > 0: 
            class_name = class_list[class_id] if class_id < len(class_list) else f"未知类别_{class_id}"
            max_global_id = global_instance_counter[class_id]
            avg_instances = total_stats[class_id] / image_count if image_count > 0 else 0
            print(f"{class_id:>8d} {class_name:>20} {total_stats[class_id]:>10d} {max_global_id:>12d} {avg_instances:>10.2f}")
    
    print("-" * 80)
    total_global_instances = sum(global_instance_counter.values())
    print(f"{'total':>8} {'all things classes':>20} {dataset_total_instances:>10d} {total_global_instances:>12d} {dataset_total_instances/image_count if image_count > 0 else 0:>10.2f}")
    print(f"{'='*80}")
    
   
    stats_output_path = os.path.join(output_folder, "global_instance_stats.json")
    stats_data = {
        "image_count": image_count,
        "total_instances_in_dataset": dataset_total_instances,
        "total_global_instances_assigned": total_global_instances,
        "encoding_info": {
            "format": "RGB encoded panoptic segmentation",
            "encoding_function": "id2rgb",
            "decoding_function": "rgb2id",
            "note": "32-bit IDs encoded as RGB values"
        },
        "class_stats": {
            str(class_id): {
                "class_name": class_list[class_id] if class_id < len(class_list) else f"unknown class_{class_id}",
                "instances_in_dataset": total_stats[class_id],
                "max_global_instance_id": global_instance_counter[class_id]
            }
            for class_id in thing_classes if total_stats[class_id] > 0
        },
        "global_instance_counter": global_instance_counter
    }
    
    with open(stats_output_path, 'w', encoding='utf-8') as f:
        json.dump(stats_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nglobal instance statistics saved to: {stats_output_path}")
    print(f"all images saved using RGB encoding, can be decoded using rgb2id function")
    
    return total_stats, global_instance_counter

def rgb2id(rgb_map):

    if len(rgb_map.shape) != 3 or rgb_map.shape[2] != 3:
        raise ValueError("input must be 3 channel RGB image")
    
    id_map = np.zeros(rgb_map.shape[:2], dtype=np.uint32)
    
   
    for i in range(3):
        id_map += rgb_map[:, :, i].astype(np.uint32) * (256 ** i)
    
    return id_map

def load_panoptic_rgb_pil(rgb_path):

    pil_image = Image.open(rgb_path)
    
   
    if pil_image.mode != 'RGB':
        pil_image = pil_image.convert('RGB')
    
   
    rgb_array = np.array(pil_image)
    
   
    id_image = rgb2id(rgb_array)
    
    return id_image

def create_coco_annotation_from_mask(mask_array, category_id, instance_id, image_id):
   
    binary_mask = mask_array.astype(np.uint8)
    
   
    rle = mask_utils.encode(np.asfortranarray(binary_mask))
    
   
    area = int(mask_utils.area(rle))
    bbox = mask_utils.toBbox(rle).tolist()
    
   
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
   
    class_list = classes
    
    stuff_classes = [29,30,31,32,33,34,35,36,37,38,39]
    thing_classes =[0,1,2,3,4,5,6,7,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]
    
    categories = []
    
    for idx, class_name in enumerate(class_list):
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

    height, width = panoptic_final.shape
    colored_vis = np.zeros((height, width, 3), dtype=np.uint8)
    
    
    unique_ids = np.unique(panoptic_final)
    
    for unique_id in unique_ids:
        if unique_id == 0: 
            continue
            
       
        class_id = unique_id >> 17
        instance_id = unique_id & ((1 << 17) - 1)
        
       
        if class_id < len(fixed_colors):
            base_color = np.array(fixed_colors[class_id])
            
           
            if instance_id > 0: 
               
                color_offset = (instance_id * 15) % 50 - 25  #
                modified_color = np.clip(base_color + color_offset, 0, 255)
            else: 
                modified_color = base_color
            
           
            mask = (panoptic_final == unique_id)
            colored_vis[mask] = modified_color
    
    return colored_vis

def create_legend_image(fixed_colors, class_list, stuff_classes, thing_classes):
 
    fig, ax = plt.subplots(figsize=(12, len(class_list) * 0.3))
    
    y_pos = 0
    for i, class_name in enumerate(class_list):
        if i < len(fixed_colors):
            color = np.array(fixed_colors[i]) / 255.0 
            
           
            rect = patches.Rectangle((0, y_pos), 1, 0.8, 
                                   facecolor=color, edgecolor='black', linewidth=0.5)
            ax.add_patch(rect)
            
           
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

def convert_semantic_to_panoptic_with_json(input_folder, output_folder):
   
    
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(os.path.join(output_folder, "panoptic_colored_cls"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "panoptic_rgb_ids"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "panoptic_seg_ids"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, "annotations"), exist_ok=True)
    
   
    class_list = classes
    
    print(f"total {len(class_list)} classes")

    stuff_classes = [29,30,31,32,33,34,35,36,37,38,39]
    thing_classes =[0,1,2,3,4,5,6,7,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28]
    
   
    coco_data = {
        "info": {
            "description": "RS Panoptic Segmentation Dataset",
            "version": "1.0",
            "year": 2025,
            "date_created": "2025"
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": create_coco_categories()
    }
    
   
    global_instance_counter = {class_id: 0 for class_id in thing_classes}
    
   
    total_stats = {class_id: 0 for class_id in thing_classes}
    image_count = 0
    dataset_total_instances = 0
    
   
    files = [f for f in os.listdir(input_folder) if f.endswith('.png') or f.endswith('.tif')]
    files.sort()
    
    print(f"start batch conversion, total {len(files)} images...")
    
    for filename in tqdm(files, desc="convert semantic to panoptic"):
       
        input_path = os.path.join(input_folder, filename)
        semantic_label = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        
        if semantic_label is None:
            print(f"cannot read file: {input_path}")
            continue
        
        image_count += 1
        image_id = image_count
        
       
        height, width = semantic_label.shape
        coco_data["images"].append({
            "id": image_id,
            "width": int(width),
            "height": int(height),
            "file_name": filename
        })
        
       
        panoptic_result, current_stats, current_total, global_instance_counter = semantic2panoptic_bit_encoding(
            semantic_pred=semantic_label,
            stuff_classes=stuff_classes,
            thing_classes=thing_classes,
            area_thresh=10,
            show_classes=False,
            global_instance_counter=global_instance_counter
        )
        
       
        for class_id, count in current_stats.items():
            total_stats[class_id] += count
        
        dataset_total_instances += current_total
        
       
        panoptic_final = np.max(panoptic_result, axis=2)
        
       
        segments_info = []
        
       
        for stuff_class in stuff_classes:
            if stuff_class in np.unique(semantic_label):
               
                stuff_mask = (semantic_label == stuff_class).astype(np.uint8)
                
                if np.any(stuff_mask):
                   
                    segment_id = stuff_class << 17
                    
                   
                    rle = mask_utils.encode(np.asfortranarray(stuff_mask))
                    area = int(mask_utils.area(rle))
                    bbox = mask_utils.toBbox(rle).tolist()
                    
                    segments_info.append({
                        "id": int(segment_id),
                        "category_id": int(stuff_class),
                        "iscrowd": 0,
                        "area": area,
                        "bbox": bbox
                    })
        
       
        for thing_class in thing_classes:
            if thing_class in np.unique(semantic_label):
               
                class_mask = (panoptic_result[:, :, thing_class] > 0)
                unique_ids = np.unique(panoptic_result[:, :, thing_class])
                unique_ids = unique_ids[unique_ids > 0]
                
                for segment_id in unique_ids:
                   
                    instance_mask = (panoptic_result[:, :, thing_class] == segment_id).astype(np.uint8)
                    
                    if np.any(instance_mask):
                       
                        rle = mask_utils.encode(np.asfortranarray(instance_mask))
                        area = int(mask_utils.area(rle))
                        bbox = mask_utils.toBbox(rle).tolist()
                        
                        segments_info.append({
                            "id": int(segment_id),
                            "category_id": int(thing_class),
                            "iscrowd": 0,
                            "area": area,
                            "bbox": bbox
                        })
        
       
        coco_data["annotations"].append({
            "image_id": image_id,
            "file_name": filename,
            "segments_info": segments_info
        })
        
       
        rgb_panoptic = id2rgb(panoptic_final)
        
       
        output_path = os.path.join(output_folder, "panoptic_rgb_ids", filename)
        if not output_path.endswith('.png'):
            output_path = output_path.replace('.tif', '.png')
        
        pil_image = Image.fromarray(rgb_panoptic, mode='RGB')
        pil_image.save(output_path)
        
       
        id_output_path = os.path.join(output_folder, "panoptic_seg_ids", filename)
        if not id_output_path.endswith('.png'):
            id_output_path = id_output_path.replace('.tif', '.png')
        
        id_image = Image.fromarray(panoptic_final.astype(np.uint32), mode='I')
        id_image.save(id_output_path)
        
        
        colored_output_path = os.path.join(output_folder, "panoptic_colored_cls", filename)
        if not colored_output_path.endswith('.png'):
            colored_output_path = colored_output_path.replace('.tif', '.png')
        
       
        colored_vis = create_panoptic_visualization(panoptic_final, fixed_colors, class_list)
        Image.fromarray(colored_vis).save(colored_output_path)
    
   
    legend_fig = create_legend_image(fixed_colors, class_list, stuff_classes, thing_classes)
    legend_path = os.path.join(output_folder, "color_legend.png")
    legend_fig.savefig(legend_path, dpi=300, bbox_inches='tight')
    plt.close(legend_fig)
    
    print(f"  - color legend: {legend_path}")
    
   
    json_output_path = os.path.join(output_folder, "annotations", "panoptic_annotations.json")
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(coco_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nCOCO format annotations saved to: {json_output_path}")
    
   
    # Output final statistics
    print(f"\n{'='*80}")
    print(f"Dataset Global Instance Statistics Report")
    print(f"{'='*80}")
    print(f"Analyzed images: {image_count}")
    print(f"Total instances: {dataset_total_instances}")
    print(f"Generated files:")
    print(f"  - COCO JSON annotations: {json_output_path}")
    print(f"  - RGB encoded images: {output_folder}/panoptic_rgb_ids/")
    print(f"  - Original ID images: {output_folder}/panoptic_seg_ids/")
    print(f"  - Class color visualizations: {output_folder}/panoptic_colored_cls/")
    
    return total_stats, global_instance_counter, coco_data

# Add new call in main function
if __name__ == "__main__":
    # Batch process with global instance IDs and generate COCO format JSON
    input_folder = "train/loveDA/remap_cocopano_gt_id"  # Semantic segmentation label folder
    output_folder = "train/loveDA/gt_remap_panoptic_coco_anno"  # Panoptic segmentation label output folder
    
    print("Starting global instance ID batch conversion and generating COCO format annotations...")
    total_stats, final_counter, coco_data = convert_semantic_to_panoptic_with_json(
        input_folder, output_folder
    )
    print("Global instance ID batch conversion completed!")