# X-SAM 第一阶段训练数据格式要求

## 概述

X-SAM的第一阶段训练需要全景分割（Panoptic Segmentation）数据，支持两种类型的分割：
- **Thing类别**: 可计数的实例对象（如人、车、动物等）
- **Stuff类别**: 不可计数的材质区域（如天空、地面、建筑等）

## 数据目录结构

```
xsam_data/sota/
├── images/                    # 原始图像文件
│   ├── image1.png
│   ├── image2.png
│   └── ...
├── panoptic_labels/          # 全景分割标签
│   ├── image1.png
│   ├── image2.png
│   └── ...
├── annotations/              # 标注文件
│   └── panoptic_annotations.json
└── dataset_info.json         # 数据集信息（可选）
```

## 图像要求

### 格式
- **支持格式**: PNG, TIF
- **推荐格式**: PNG
- **颜色模式**: RGB（推荐）或灰度

### 尺寸
- **最小尺寸**: 256x256
- **推荐尺寸**: 1024x1024 或更大
- **最大尺寸**: 无限制（但会影响训练效率）

## 全景分割标签要求

### 编码方式
使用RGB位移编码（RGB Displacement Encoding）：
```
object_id = (class_id << 17) + instance_id
```

### 解码公式
```python
class_id = object_id >> 17
instance_id = object_id & ((1 << 17) - 1)
```

### 类别ID范围
- **Thing类别**: 0-28（29个实例类）
- **Stuff类别**: 29-38（10个材质类）
- **总计**: 39个类别

### 标签格式
- **文件格式**: PNG
- **颜色模式**: RGB
- **像素值**: 每个像素的RGB值对应一个全景分割ID

## 标注文件格式

### 基本结构
```json
{
  "images": [
    {
      "file_name": "image1.png",
      "image_id": 1,
      "height": 1024,
      "width": 1024,
      "segments_info": [
        {
          "id": 131072,        // 全景分割ID
          "category_id": 0,    // 类别ID
          "isthing": true,     // 是否为Thing类别
          "area": 1024,        // 区域面积
          "bbox": [x, y, w, h] // 边界框
        }
      ]
    }
  ],
  "categories": [
    {
      "id": 0,
      "name": "person",
      "isthing": true,
      "supercategory": "thing"
    }
  ]
}
```

### 必需字段
- **images**: 图像信息列表
- **categories**: 类别信息列表

### 图像信息字段
- **file_name**: 图像文件名
- **image_id**: 图像唯一ID
- **height**: 图像高度
- **width**: 图像宽度
- **segments_info**: 分割信息列表

### 分割信息字段
- **id**: 全景分割ID（从RGB标签解码得到）
- **category_id**: 类别ID（0-38）
- **isthing**: 是否为Thing类别
- **area**: 分割区域面积（像素数）
- **bbox**: 边界框 [x, y, width, height]

### 类别信息字段
- **id**: 类别ID（0-38）
- **name**: 类别名称
- **isthing**: 是否为Thing类别
- **supercategory**: 超类别（"thing" 或 "stuff"）

## 数据验证要点

### 1. 目录结构检查
- [ ] `images/` 目录存在且包含图像文件
- [ ] `panoptic_labels/` 目录存在且包含标签文件
- [ ] `annotations/` 目录存在且包含标注文件

### 2. 文件数量检查
- [ ] 图像文件数量 = 标签文件数量
- [ ] 图像文件名与标签文件名匹配

### 3. 图像格式检查
- [ ] 图像可以正常打开
- [ ] 图像尺寸合理（建议1024x1024以上）
- [ ] 图像颜色模式正确（推荐RGB）

### 4. 标签格式检查
- [ ] 标签为RGB模式
- [ ] 标签尺寸与对应图像一致
- [ ] RGB值范围合理（通常0-255）

### 5. 标注文件检查
- [ ] JSON格式正确
- [ ] 包含必需的字段
- [ ] 类别ID在有效范围内（0-38）
- [ ] 图像ID与文件名对应

### 6. 数据一致性检查
- [ ] 标注中的图像数量与实际图像文件数量一致
- [ ] 每个图像都有对应的标签和标注
- [ ] 分割ID与类别ID对应关系正确

## 常见问题及解决方案

### 问题1: 图像和标签数量不匹配
**原因**: 数据转换过程中某些文件丢失
**解决**: 检查源数据完整性，重新运行转换脚本

### 问题2: 标签不是RGB模式
**原因**: 标签文件格式不正确
**解决**: 确保标签文件为RGB模式，检查转换脚本

### 问题3: 类别ID超出范围
**原因**: 原始数据类别过多
**解决**: 重新映射类别ID到0-38范围

### 问题4: 标注文件格式错误
**原因**: JSON格式不正确或缺少必需字段
**解决**: 检查JSON语法，确保包含所有必需字段

### 问题5: 内存不足
**原因**: 图像尺寸过大或数量过多
**解决**: 调整图像尺寸，分批处理数据

## 使用验证脚本

### 完整验证
```bash
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/pxy/
python data_format_validator.py --data_root /path/to/your/data
```

### 快速检查
```bash
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/pxy/
python quick_format_check.py --data_root /path/to/your/data
```

## 下一步

数据格式验证通过后，您可以：
1. 修改训练配置文件中的数据路径
2. 开始X-SAM第一阶段训练
3. 监控训练过程，确保没有数据相关错误

## 联系支持

如果遇到数据格式问题，请检查：
1. 数据转换脚本是否正确执行
2. 源数据是否完整
3. 文件路径是否正确
4. 依赖包是否完整安装 