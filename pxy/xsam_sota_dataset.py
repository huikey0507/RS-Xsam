from xsam.dataset import GenericSegDataset
import numpy as np
from PIL import Image
import os

class SotaLandCoverDataset(GenericSegDataset):
    """SOTA土地覆盖数据集，兼容X-SAM"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def _load_ann_data(self):
        """加载标注数据"""
        # 读取全景分割RGB标签
        seg_map_path = self.data_dict.get("seg_map")
        if seg_map_path:
            # 从RGB标签解码为全景分割ID
            seg_map = Image.open(seg_map_path).convert("RGB")
            seg_map = np.array(seg_map)
            
            # 解码RGB为全景分割ID
            panoptic_ids = self._rgb2id(seg_map)
            
            # 转换为X-SAM需要的格式
            mask_labels, class_labels = self._panoptic_to_masks(panoptic_ids)
            
            self.data_dict.update({
                "mask_labels": mask_labels,
                "class_labels": class_labels,
            })
        
        return self.data_dict
    
    def _rgb2id(self, rgb_map):
        """RGB编码转换为全景分割ID"""
        if len(rgb_map.shape) != 3 or rgb_map.shape[2] != 3:
            raise ValueError("输入必须是3通道RGB图像")
        
        id_map = np.zeros(rgb_map.shape[:2], dtype=np.uint32)
        
        # 从RGB三个通道重建ID
        for i in range(3):
            id_map += rgb_map[:, :, i].astype(np.uint32) * (256 ** i)
        
        return id_map
    
    def _panoptic_to_masks(self, panoptic_ids):
        """全景分割ID转换为掩码和类别标签"""
        unique_ids = np.unique(panoptic_ids)
        unique_ids = unique_ids[unique_ids > 0]  # 排除背景
        
        mask_labels = []
        class_labels = []
        
        for panoptic_id in unique_ids:
            # 解码类别ID和实例ID
            class_id = panoptic_id >> 17
            instance_id = panoptic_id & ((1 << 17) - 1)
            
            # 只保留thing类别 (实例类)
            if instance_id > 0 and class_id < 29:  # 0-28是thing类别
                # 创建掩码
                mask = (panoptic_ids == panoptic_id)
                mask_labels.append(mask.astype(np.uint8))
                class_labels.append(class_id)
        
        if len(mask_labels) == 0:
            mask_labels = np.zeros((0, panoptic_ids.shape[0], panoptic_ids.shape[1]))
            class_labels = np.zeros((0,), dtype=np.int64)
        else:
            mask_labels = np.stack(mask_labels)
            class_labels = np.array(class_labels, dtype=np.int64)
        
        return mask_labels, class_labels 