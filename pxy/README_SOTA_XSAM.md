# SOTA数据集X-SAM训练指南

## 文件说明

### 1. `convert_sota_to_xsam.py`
- **功能**: 将SOTA数据集转换为X-SAM兼容格式
- **输入**: `/mnt_llm_A100_V1/pxy/data/landdiscover_panoptic/train/SOTA/gt_remap_panoptic_coco_dense/`
- **输出**: `/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/`

### 2. `xsam_sota_dataset.py`
- **功能**: 自定义数据集类，兼容X-SAM
- **特点**: 支持RGB位移编码的全景分割标签

### 3. `xsam_sota_train.py`
- **功能**: X-SAM训练配置文件
- **用途**: 使用SOTA数据集进行X-SAM第一阶段训练

## 使用步骤

### 第一步: 数据转换
```bash
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/pxy/
python convert_sota_to_xsam_format.py
```

### 第二步: 检查转换结果
```bash
ls -la /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/
# 应该看到:
# - images/ (原始图像)
# - panoptic_labels/ (全景分割标签)
# - annotations/ (标注文件)
# - dataset_info.json (数据集信息)
```

### 第三步: 开始训练
```bash
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/
python -m xsam.train --config xsam_sota_train.py
```

## 数据格式说明

### 全景分割标签编码
- **编码方式**: RGB位移编码
- **公式**: `object_id = (class_id << 17) + instance_id`
- **解码**: `class_id = object_id >> 17, instance_id = object_id & ((1 << 17) - 1)`

### 类别分布
- **Thing类别**: 0-28 (29个实例类)
- **Stuff类别**: 29-38 (10个材质类)
- **总计**: 39个类别

## 注意事项

1. **路径正确性**: 确保所有路径都正确指向实际位置
2. **数据完整性**: 转换后检查图像、标签、标注是否完整
3. **内存需求**: 大规模数据集可能需要足够的内存和存储空间
4. **依赖检查**: 确保已安装所有必要的Python包

## 故障排除

### 常见问题
1. **路径不存在**: 检查源数据路径是否正确
2. **权限问题**: 确保有写入目标目录的权限
3. **依赖缺失**: 安装缺失的Python包

### 调试建议
1. 先运行转换脚本，检查输出信息
2. 验证转换后的数据格式
3. 小规模测试训练，确认配置正确

## 联系信息

如有问题，请检查：
1. 文件路径是否正确
2. 数据格式是否符合预期
3. 依赖包是否完整安装 