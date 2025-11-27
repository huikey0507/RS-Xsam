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


original_thing_classes = [8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
original_stuff_classes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0]

def create_remapped_classes():

    new_thing_classes = list(range(len(original_thing_classes)))
    new_stuff_classes = list(range(len(original_thing_classes), len(original_thing_classes) + len(original_stuff_classes)))

    old_to_new_mapping = {}
    new_to_old_mapping = {}


    for i, old_id in enumerate(original_thing_classes):
        new_id = i
        old_to_new_mapping[old_id] = new_id
        new_to_old_mapping[new_id] = old_id


    for i, old_id in enumerate(original_stuff_classes):
        new_id = len(original_thing_classes) + i
        old_to_new_mapping[old_id] = new_id
        new_to_old_mapping[new_id] = old_id
    
    
    return new_thing_classes, new_stuff_classes, old_to_new_mapping, new_to_old_mapping

def remap_semantic_labels(semantic_pred, old_to_new_mapping):

    remapped_semantic = np.zeros_like(semantic_pred)
    
    for old_id, new_id in old_to_new_mapping.items():
        mask = (semantic_pred == old_id)
        remapped_semantic[mask] = new_id
    
    return remapped_semantic

def create_remapped_color_list(original_colors, old_to_new_mapping, total_classes=37):

    remapped_colors = [[0, 0, 0]] * total_classes  
    
    for old_id, new_id in old_to_new_mapping.items():
        if old_id < len(original_colors):
            remapped_colors[new_id] = original_colors[old_id]
    
    return remapped_colors

def process_remapped_labels(input_folder, output_folder, class_json_path):

    new_thing_classes, new_stuff_classes, old_to_new_mapping, new_to_old_mapping = create_remapped_classes()
    
    
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(output_folder + "/remap_cocopano_gt_id", exist_ok=True)
    

    with open(class_json_path, 'r', encoding='utf-8') as f:
        class_list = json.load(f)
    
    print(f"total {len(class_list)} classes")
    

    remapped_class_list = [""] * len(class_list)
    for old_id, new_id in old_to_new_mapping.items():
        if old_id < len(class_list):
            remapped_class_list[new_id] = class_list[old_id]
    
    remapped_colors = create_remapped_color_list(fixed_colors, old_to_new_mapping)
    
  
    remapped_color_dict = {}
    for new_id, color in enumerate(remapped_colors):
        if new_id < len(remapped_class_list) and remapped_class_list[new_id]:  
            remapped_color_dict[str(new_id)] = {
                "rgb": color,
                "class_name": remapped_class_list[new_id],
                "class_type": "Thing" if new_id in new_thing_classes else 
                             "Stuff" if new_id in new_stuff_classes else "Other"
            }
    
   
    print("=== class remapping information ===")
    num_thing = len(new_thing_classes)
    num_stuff = len(new_stuff_classes)
    print(f"new order: Thing(0-{num_thing-1}) + Stuff({num_thing}-{num_thing+num_stuff-1})")
    print(f"total classes: {num_thing + num_stuff}")
    print(f"original thing classes: {len(original_thing_classes)}")
    print(f"original stuff classes: {len(original_stuff_classes)}")
    print(f"new thing class ID range: {min(new_thing_classes)}-{max(new_thing_classes)}")
    print(f"new stuff class ID range: {min(new_stuff_classes)}-{max(new_stuff_classes)}")
    
    print("\n=== Thing class mapping table ===")
    print(f"{'original ID':>6} {'new ID':>6} {'class name':>20}")
    print("-" * 40)
    for old_id in original_thing_classes:
        new_id = old_to_new_mapping[old_id]
        class_name = class_list[old_id] if old_id < len(class_list) else f"未知_{old_id}"
        print(f"{old_id:>6d} {new_id:>6d} {class_name:>20}")
    
    print("\n=== Stuff class mapping table ===")
    print(f"{'original ID':>6} {'new ID':>6} {'class name':>20}")
    print("-" * 40)
    for old_id in original_stuff_classes:
        new_id = old_to_new_mapping[old_id]
        class_name = class_list[old_id] if old_id < len(class_list) else f"未知_{old_id}"
        print(f"{old_id:>6d} {new_id:>6d} {class_name:>20}")
    
    #
    original_class_counts = {}
    remapped_class_counts = {}
    processed_images = 0
    
   
    files = [f for f in os.listdir(input_folder) if f.endswith('.png') or f.endswith('.tif')]
    files.sort()
    
    print(f"\nstart batch remapping, total {len(files)} images...")
    
    for filename in tqdm(files, desc="remapping class ID"):
       
        input_path = os.path.join(input_folder, filename)
        semantic_label = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        
        if semantic_label is None:
            print(f"cannot read file: {input_path}")
            continue
        
        processed_images += 1
        
    
        unique_original = np.unique(semantic_label)
        for class_id in unique_original:
           
            class_id = int(class_id)
            if class_id not in original_class_counts:
                original_class_counts[class_id] = 0
            original_class_counts[class_id] += int(np.sum(semantic_label == class_id))
        
       
        remapped_label = remap_semantic_labels(semantic_label, old_to_new_mapping)
        
     
        unique_remapped = np.unique(remapped_label)
        for class_id in unique_remapped:
            
            class_id = int(class_id)
            if class_id not in remapped_class_counts:
                remapped_class_counts[class_id] = 0
            remapped_class_counts[class_id] += int(np.sum(remapped_label == class_id))
        
     
        output_label_path = os.path.join(output_folder, 'remap_cocopano_gt_id', filename)
        cv2.imwrite(output_label_path, remapped_label)
    
  

    for class_id in original_class_counts.keys():
        if class_id < len(class_list):
            class_name = class_list[class_id]
            if class_id in original_thing_classes:
                class_type = "Thing"
            elif class_id in original_stuff_classes:
                class_type = "Stuff"
            else:
                class_type = "Other"
            pixel_count = original_class_counts[class_id]
            print(f"{class_id:>6d} {class_name:>20} {pixel_count:>12d} {class_type:>8}")
    
  
    for new_class_id in remapped_class_counts.keys():
        if new_class_id < len(remapped_class_list):
            old_class_id = new_to_old_mapping[new_class_id]
            class_name = remapped_class_list[new_class_id]
            if new_class_id in new_thing_classes:
                class_type = "Thing"
            elif new_class_id in new_stuff_classes:
                class_type = "Stuff"
            else:
                class_type = "Other"
            pixel_count = remapped_class_counts[new_class_id]
            print(f"{new_class_id:>6d} {old_class_id:>6d} {class_name:>20} {pixel_count:>12d} {class_type:>8}")
    
  
    num_thing = len(new_thing_classes)
    num_stuff = len(new_stuff_classes)
    mapping_info = {
        "remapping_description": f"class remapping: Thing class(0-{num_thing-1}) + Stuff class({num_thing}-{num_thing+num_stuff-1})",
        "new_thing_classes": [int(x) for x in new_thing_classes], 
        "new_stuff_classes": [int(x) for x in new_stuff_classes], 
        "old_to_new_mapping": {str(k): int(v) for k, v in old_to_new_mapping.items()},  
        "new_to_old_mapping": {str(k): int(v) for k, v in new_to_old_mapping.items()},  
        "remapped_class_list": remapped_class_list,
        "remapped_colors": {
            "description": "remapped class color dictionary, key is new class ID string, value contains RGB color, class name and type",
            "color_format": "RGB format, value range 0-255",
            "colors": remapped_color_dict
        },
        "original_colors": {
            "description": "original class color dictionary, key is original class ID string",
            "colors": {str(i): {"rgb": color, "class_name": class_list[i] if i < len(class_list) else f"未知_{i}"} 
                      for i, color in enumerate(fixed_colors) if i < len(class_list)}
        },
        "statistics": {
            "processed_images": int(processed_images),
            "original_class_counts": {str(k): int(v) for k, v in original_class_counts.items()},  
            "remapped_class_counts": {str(k): int(v) for k, v in remapped_class_counts.items()}   
        }
    }
    
    mapping_output_path = os.path.join(output_folder, "remapping_info.json")
    with open(mapping_output_path, 'w', encoding='utf-8') as f:
        json.dump(mapping_info, f, indent=2, ensure_ascii=False)
    

    
    
    return mapping_info

def create_colored_visualization(label_image, color_list):

    height, width = label_image.shape
    colored_image = np.zeros((height, width, 3), dtype=np.uint8)
    
    unique_labels = np.unique(label_image)
    
    for label in unique_labels:
        if label < len(color_list):
           
            bgr_color = color_list[label][::-1]  
            mask = (label_image == label)
            colored_image[mask] = bgr_color
    
    return colored_image

if __name__ == "__main__":

    input_folder = 'lbl'  
    output_folder = 'gt_remapped' 
    class_json_path = "floodnet.json"  
    
   
    num_thing = len(original_thing_classes)
    num_stuff = len(original_stuff_classes)
   
    mapping_info = process_remapped_labels(input_folder, output_folder, class_json_path)
   