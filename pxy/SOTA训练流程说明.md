# 🎯 SOTA数据集X-SAM训练流程说明

## 📋 **概述**

本文档详细说明了如何使用SOTA全景分割数据集训练X-SAM的第一阶段（Stage 1）模型。

## 🏗️ **数据准备**

### **1. 数据转换完成**
- ✅ 数据已转换为标准COCO格式
- ✅ 包含`segments_info`字段
- ✅ RGB标签编码正确

### **2. 数据拷贝完成**
```bash
# 数据已拷贝到X-SAM目录结构：
xsam_data/sota/
├── images/                    # 原始图像
├── panoptic_labels/          # RGB全景标签
└── annotations.json          # COCO格式标注
```

## ⚙️ **配置文件**

### **1. 训练配置文件**
- **位置**: `xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py`
- **特点**: 专门为SOTA数据集优化

### **2. 主要配置参数**
```python
# 数据路径
data_root = "./xsam_data/sota/"
data_path = "annotations.json"
image_folder = "images"
panseg_map_folder = "panoptic_labels"

# 训练参数
batch_size = 2                    # 每GPU批次大小
accumulative_counts = 2           # 累积步数
max_epochs = 20                   # 训练轮数
lr = 1e-4                        # 学习率
save_steps = 1000                # 保存频率
```

## 🚀 **训练流程**

### **步骤1: 验证数据格式**
```bash
# 进入X-SAM目录
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/

# 运行数据验证脚本
python pxy/validate_sota_data.py
```

### **步骤2: 启动训练**
```bash
# 方法1: 使用训练启动脚本（推荐）
python pxy/start_sota_training.py

# 方法2: 直接运行训练命令
python -m xtuner.cli.train \
    xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py \
    --deepspeed deepspeed_configs/ds_config_zero2.json
```

## 📊 **训练监控**

### **1. 日志输出**
- 训练进度
- 损失值变化
- 学习率调整
- 模型保存信息

### **2. 检查点保存**
- 位置: `wkdrs/` 目录
- 频率: 每1000步
- 保留数量: 最多3个

### **3. 训练状态**
- 按 `Ctrl+C` 可以安全停止训练
- 支持断点续训
- 自动保存最佳模型

## 🔍 **数据格式要求**

### **1. 标注文件结构**
```json
{
    "images": [
        {
            "id": 1,
            "file_name": "image1.jpg",
            "width": 1920,
            "height": 1080,
            "segments_info": [
                {
                    "id": 1,
                    "category_id": 0,
                    "area": 1000,
                    "bbox": [x, y, w, h],
                    "iscrowd": 0
                }
            ]
        }
    ],
    "categories": [
        {
            "id": 0,
            "name": "person",
            "supercategory": "person",
            "isthing": 1
        }
    ]
}
```

### **2. RGB标签要求**
- 格式: PNG或JPG
- 通道: 3通道RGB
- 编码: `panoptic_id = (class_id << 17) + instance_id`
- 解码: `id = R + G*256 + B*256^2`

## ⚠️ **注意事项**

### **1. 硬件要求**
- GPU: 建议16GB以上显存
- 内存: 建议32GB以上
- 存储: 确保有足够空间保存模型

### **2. 训练时间**
- 预计时间: 根据数据量和硬件配置
- 建议先运行少量epoch验证
- 可以调整batch_size适应显存

### **3. 常见问题**
- **显存不足**: 减少batch_size或使用梯度累积
- **数据加载慢**: 减少num_workers
- **训练中断**: 支持断点续训

## 🎯 **下一步计划**

### **1. 单数据集训练验证**
- 确保训练流程正常
- 验证损失收敛
- 测试模型推理

### **2. 多数据集合并训练**
- 准备第二个数据集
- 解决类别ID冲突
- 使用ConcatDataset合并

### **3. 模型评估和优化**
- 在验证集上评估性能
- 调整超参数
- 模型集成和优化

## 📞 **技术支持**

如果在训练过程中遇到问题：

1. **检查日志输出**，寻找错误信息
2. **验证数据格式**，确保符合要求
3. **调整训练参数**，适应硬件环境
4. **参考X-SAM文档**，了解更多细节

---

**祝您训练顺利！** 🚀 