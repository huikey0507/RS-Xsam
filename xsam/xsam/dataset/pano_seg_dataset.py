"""
Pano数据集类，处理背景类和类别ID映射
将pano数据集的类别ID（1-68，不连续）映射到模型的连续类别ID（0-40）
"""
import json
import os
from xsam.dataset import GenericSegDataset
import torch
import numpy as np


class PanoSegDataset(GenericSegDataset):
    """Pano数据集，自动处理类别ID映射和背景类"""
    
    def custom_init(self, **kwargs):
        """在父类初始化后调用，此时data_path已经设置"""
        super().custom_init(**kwargs)
        # 初始化类别ID映射表
        self._init_category_mapping()
    
    def _init_category_mapping(self):
        """初始化类别ID映射表：pano类别ID -> 模型类别ID (0-40)"""
        # 读取标注文件，获取所有实际使用的类别ID
        with open(self.data_path, 'r') as f:
            coco_data = json.load(f)
        
        # 统计所有实际使用的类别ID
        cat_ids_in_segments = set()
        for ann in coco_data.get('annotations', []):
            for seg in ann.get('segments_info', []):
                cat_ids_in_segments.add(seg['category_id'])
        
        # 创建映射表：pano类别ID -> 模型类别ID (0, 1, 2, ...)
        sorted_cat_ids = sorted(cat_ids_in_segments)
        self.cat_id_mapping = {cat_id: idx for idx, cat_id in enumerate(sorted_cat_ids)}
        self.reverse_mapping = {idx: cat_id for cat_id, idx in self.cat_id_mapping.items()}
        
        print(f"PanoSegDataset: 初始化类别映射，共{len(self.cat_id_mapping)}个类别")
        print(f"  类别ID范围: {min(sorted_cat_ids)} - {max(sorted_cat_ids)}")
        print(f"  映射到模型类别: 0 - {len(self.cat_id_mapping) - 1}")
    
    def _decode_mask(self, data_dict):
        """重写_decode_mask方法，处理类别ID映射"""
        if "panoptic" in self.data_name:
            segments_info = data_dict.get("segments_info", None)
            seg_map_path = data_dict.get("seg_map", None)
            if seg_map_path is None:
                height, width = data_dict["image_size"]
                mask_labels = torch.zeros((0, height, width))
                class_labels = torch.zeros((0,))
            else:
                from panopticapi.utils import rgb2id
                from PIL import Image
                
                # 加载分割图
                seg_map = Image.open(os.path.join(self.panseg_map_folder, seg_map_path)).convert("RGB")
                seg_map = rgb2id(np.array(seg_map))

                mask_labels = []
                class_labels = []
                for segment_info in segments_info:
                    cat_id = segment_info["category_id"]
                    if not segment_info["iscrowd"]:
                        # 映射类别ID：pano类别ID -> 模型类别ID
                        if cat_id in self.cat_id_mapping:
                            mapped_cat_id = self.cat_id_mapping[cat_id]
                            mask = seg_map == segment_info["id"]
                            class_labels.append(mapped_cat_id)
                            mask_labels.append(mask)
                        # 如果类别ID不在映射表中，跳过（理论上不应该发生）
                
                if len(mask_labels) == 0:
                    mask_labels = torch.zeros((0, seg_map.shape[-2], seg_map.shape[-1]))
                    class_labels = torch.zeros((0,), dtype=torch.int64)
                else:
                    mask_labels = torch.stack([torch.from_numpy(np.ascontiguousarray(x.copy())) for x in mask_labels])
                    class_labels = torch.tensor(np.array(class_labels), dtype=torch.int64)

            del data_dict["segments_info"]
            del data_dict["seg_map"]
            data_dict.update(
                {
                    "mask_labels": mask_labels,
                    "class_labels": class_labels,
                }
            )
        else:
            # 对于非panoptic任务，使用父类的方法
            return super()._decode_mask(data_dict)

        return data_dict

