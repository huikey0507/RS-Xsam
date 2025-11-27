import json
import os
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

# List of "thing" category IDs that should be converted to instance annotations.
# This should match the definition in the original data creation script.
THING_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]

def rgb2id(rgb_map):
    """
    Converts an RGB-encoded ID image back to a 2D array of integer IDs.
    """
    if len(rgb_map.shape) != 3 or rgb_map.shape[2] != 3:
        raise ValueError("Input must be a 3-channel RGB image.")
    
    id_map = np.zeros(rgb_map.shape[:2], dtype=np.uint32)
    
    # Reconstruct the ID from the RGB channels
    for i in range(3):
        id_map += rgb_map[:, :, i].astype(np.uint32) * (256 ** i)
    
    return id_map

def convert_panoptic_to_instance(panoptic_json_path, rgb_mask_folder, output_instance_json_path):
    """
    Converts COCO panoptic segmentation annotations to instance segmentation annotations.

    Args:
        panoptic_json_path (str): Path to the panoptic annotation JSON file.
        rgb_mask_folder (str): Path to the folder containing RGB-encoded panoptic masks.
        output_instance_json_path (str): Path to save the output instance annotation JSON file.
    """
    print(f"Loading panoptic annotations from {panoptic_json_path}...")
    with open(panoptic_json_path, 'r', encoding='utf-8') as f:
        panoptic_data = json.load(f)

    # Create the base structure for the instance segmentation JSON file.
    # Info, licenses, images, and categories are copied directly.
    instance_data = {
        "categories": panoptic_data.get("categories", []),
        "info": panoptic_data.get("info", {}),
        "licenses": panoptic_data.get("licenses", []),
        "images": panoptic_data.get("images", []),
        "annotations": []
    }

    # Create a mapping from image_id to panoptic annotations for quick lookup
    image_id_to_pan_ann = {ann['image_id']: ann for ann in panoptic_data.get('annotations', [])}

    instance_ann_id = 1  # Instance annotation IDs should be unique across the dataset

    print("Converting panoptic masks to instance polygons...")
    # Iterate over all images defined in the dataset
    for image_info in tqdm(panoptic_data['images'], desc="Processing Images"):
        image_id = image_info['id']
        pan_ann = image_id_to_pan_ann.get(image_id)

        if not pan_ann:
            print(f"Warning: No panoptic annotation found for image_id {image_id}. Skipping.")
            continue

        # Construct the path to the RGB mask and check for its existence
        # Ensure the filename extension is correct (.png)
        base_filename = os.path.splitext(image_info['file_name'])[0]
        rgb_mask_path = os.path.join(rgb_mask_folder, base_filename + '.png')
        
        if not os.path.exists(rgb_mask_path):
             print(f"Warning: Mask file not found at {rgb_mask_path}. Skipping image {image_id}.")
             continue
        
        # Load the RGB mask and decode it to an ID map
        rgb_mask = np.array(Image.open(rgb_mask_path))
        id_map = rgb2id(rgb_mask)

        # Process each segment described in the panoptic annotation
        for segment_info in pan_ann.get('segments_info', []):
            category_id = segment_info['category_id']

            # Only process "thing" classes for instance segmentation
            if category_id in THING_CLASSES:
                segment_id = segment_info['id']
                
                # Create a binary mask for the current instance
                binary_mask = (id_map == segment_id).astype(np.uint8)
                
                if np.sum(binary_mask) == 0:
                    continue

                # Find contours to generate polygons for the "segmentation" field
                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                if not contours:
                    continue

                # Convert contours to the COCO segmentation format: [[x1,y1,x2,y2,...], [...]]
                segmentation = []
                for contour in contours:
                    # A contour must have at least 3 points to be a valid polygon
                    if contour.shape[0] >= 3:
                        segmentation.append(contour.flatten().tolist())
                
                if not segmentation:
                    continue
                
                # Calculate area from the binary mask (pixel count)
                area = int(np.sum(binary_mask))

                # Calculate bounding box from the contours
                all_points = np.concatenate(contours)
                x, y, w, h = cv2.boundingRect(all_points)
                bbox = [int(x), int(y), int(w), int(h)]

                # Create the final annotation dictionary
                instance_annotation = {
                    "id": instance_ann_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "segmentation": segmentation,
                    "area": area,
                    "bbox": bbox,
                    "iscrowd": 0,  # Assuming no crowd regions
                }

                instance_data["annotations"].append(instance_annotation)
                instance_ann_id += 1
    
    # Save the final instance segmentation JSON file
    print(f"\nSaving {len(instance_data['annotations'])} instance annotations to {output_instance_json_path}...")
    with open(output_instance_json_path, 'w', encoding='utf-8') as f:
        json.dump(instance_data, f, indent=4, ensure_ascii=False)

    print("Conversion complete.")


if __name__ == '__main__':
    # Define the input and output paths based on the project structure
    base_folder = "train/SOTA/gt_remap_panoptic_coco"
    panoptic_json_path = os.path.join(base_folder, "annotations/panoptic_annotations.json")
    rgb_mask_folder = os.path.join(base_folder, "panoptic_rgb_ids")
    output_instance_json_path = os.path.join(base_folder, "annotations/instance_annotations.json")
    
    # Ensure the output directory exists before writing the file
    os.makedirs(os.path.dirname(output_instance_json_path), exist_ok=True)

    convert_panoptic_to_instance(
        panoptic_json_path,
        rgb_mask_folder,
        output_instance_json_path
    ) 