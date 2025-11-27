# X-SAM 训练完整指南

## 📋 目录
1. [第一阶段训练回顾](#第一阶段训练回顾)
2. [第二阶段训练](#第二阶段训练)
3. [第三阶段训练](#第三阶段训练)
4. [评测代码](#评测代码)

---

## 第一阶段训练回顾

### 1.1 训练目标
- **目标**: 训练SAM Encoder + Mask2Former Decoder的基础分割能力
- **数据**: SOTA全景分割数据集（遥感数据）
- **训练模块**: 
  - ✅ SAM Encoder (可训练)
  - ✅ Mask2Former Decoder (可训练)
  - ❌ LLM (未加入)
  - ❌ Visual Encoder (未加入)

### 1.2 训练配置文件
**位置**: `xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py`

**关键配置参数**:
```python
# 数据路径
sota_data_root = "./datas/sota/"
sota_train_data_path = sota_data_root + "train_annotations.json"
sota_train_image_folder = sota_data_root + "train/images"
sota_train_panseg_map_folder = sota_data_root + "train/panoptic_labels"

# 训练参数
batch_size = 2                    # 每GPU批次大小
accumulative_counts = 4           # 累积步数，有效batch_size=8
max_epochs = 36                   # 训练轮数
lr = 1e-4                         # 学习率
save_steps = 1000                 # 保存频率
max_norm = 0.01                   # 梯度裁剪
warmup_ratio = 0.1                # Warmup比例

# 模型配置
freeze_segmentor_encoder = True   # 冻结SAM Encoder（但实际训练时可能未冻结）
use_activation_checkpointing = True  # 启用梯度检查点节省内存
```

### 1.3 训练命令
```bash
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/

# 方法1: 使用训练启动脚本
python pxy/start_sota_training.py

# 方法2: 使用run.sh脚本
bash runs/run.sh --modes train \
    --config xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py

# 方法3: 直接使用xtuner
python -m xtuner.cli.train \
    xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py \
    --deepspeed deepspeed_configs/ds_config_zero2.json
```

### 1.4 第一阶段输出
- **检查点保存位置**: `wkdrs/s1_seg_finetune/xsam_sota_s1_finetune/pytorch_model.bin`
- **日志位置**: `wkdrs/s1_seg_finetune/xsam_sota_s1_finetune/train-*.log`
- **检查点保存频率**: 每1000步保存一次

### 1.5 第一阶段评测代码
**评测脚本**: `xsam/xsam/tools/validate_xsam_s1.py`

**使用方法**:
```bash
python xsam/xsam/tools/validate_xsam_s1.py \
    xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py \
    --checkpoint /path/to/stage1/checkpoint.pth \
    --output-dir /path/to/output/dir \
    --seed 42
```

**评测输出**:
- `evaluation_metrics.json`: 评估指标
- `predictions.json`: 预测结果
- `complete_validation_results.json`: 完整验证结果
- `evaluation_report.txt`: 评估报告
- `visualizations/`: 可视化结果

---

## 第二阶段训练

### 2.1 训练目标
- **目标**: 多模态对齐训练，让Visual Encoder (SigLIP)和LLM学会对齐
- **数据**: 图像对话数据 (LLaVA-Pretrain格式)
- **训练模块**:
  - ✅ LLM (冻结，使用LoRA)
  - ✅ Visual Encoder (冻结大部分，只训练最后3层)
  - ✅ Projector (可训练)
  - ❌ SAM Encoder (冻结，加载Stage 1权重)
  - ❌ Mask2Former (未加入)

### 2.2 训练配置文件
**位置**: `xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain.py`

**关键配置参数**:
```python
# 模型路径
llm_name_or_path = "./inits/Phi-3-mini-4k-instruct"
visual_encoder_name_or_path = "./inits/siglip2-so400m-patch14-384"
seg_encoder_name_or_path = "./inits/sam-vit-large"

# 加载Stage 1权重
s1_pretrained_pth = "./wkdrs/s1_seg_finetune/xsam_sam_large_m2f_e36_gpu16_seg_finetune/pytorch_model.bin"

# 数据路径
data_root = "./datas/img_conv_data/"
data_path = data_root + "LLaVA-Pretrain/blip_laion_cc_sbu_558k.json"
image_folder = data_root + "LLaVA-Pretrain/images"

# 训练参数
batch_size = 4                    # 每GPU批次大小
accumulative_counts = 4           # 累积步数
max_epochs = 1                    # 训练轮数（对齐预训练通常1个epoch）
lr = 1e-3                         # 学习率（对齐阶段学习率较高）
save_steps = 2000                 # 保存频率
max_norm = 1.0                    # 梯度裁剪
warmup_ratio = 0.03               # Warmup比例

# 模型冻结配置
freeze_llm = True                 # 冻结LLM
freeze_visual_encoder = True      # 冻结Visual Encoder
freeze_segmentor_encoder = True   # 冻结SAM Encoder
use_dual_encoder = True           # 使用双编码器
```

### 2.3 训练命令
```bash
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/

# 方法1: 使用run.sh脚本
bash runs/run.sh --modes train \
    --config xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain.py

# 方法2: 直接使用训练脚本
python -m xtuner.cli.train \
    xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain.py \
    --deepspeed deepspeed_configs/ds_config_zero2.json
```

### 2.4 第二阶段输出
- **检查点保存位置**: `wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain/pytorch_model.bin`
- **日志位置**: `wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain/train-*.log`

### 2.5 注意事项
1. **确保Stage 1权重存在**: 训练前检查`s1_pretrained_pth`路径是否正确
2. **数据准备**: 确保LLaVA-Pretrain格式的数据已准备好
3. **显存需求**: Stage 2需要更多显存，建议使用Deepspeed Zero2

---

## 第三阶段训练

### 3.1 训练目标
- **目标**: 混合微调，整合所有模块进行端到端训练
- **数据**: 多种分割任务数据混合
  - 通用分割 (Generic Segmentation)
  - 指代分割 (Referring Segmentation)
  - 推理分割 (Reasoning Segmentation)
  - 开放词汇分割 (Open-Vocabulary Segmentation)
  - 视觉引导分割 (Visual-Guided Segmentation)
  - 交互式分割 (Interactive Segmentation)
- **训练模块**:
  - ✅ LLM (可训练，使用LoRA)
  - ✅ Visual Encoder (可训练)
  - ✅ SAM Encoder (可训练)
  - ✅ Mask2Former Decoder (可训练)
  - ✅ Projector (可训练)
  - ✅ Connector (可训练)

### 3.2 训练配置文件
**位置**: `xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune.py`

**关键配置参数**:
```python
# 加载前两个阶段的权重
s1_pretrained_pth = "./wkdrs/s1_seg_finetune/xsam_sam_large_m2f_e36_gpu16_seg_finetune/pytorch_model.bin"
s2_pretrained_pth = "./wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain/pytorch_model.bin"

# 训练参数
batch_size = 4                    # 每GPU批次大小
accumulative_counts = 1           # 累积步数（Stage 3通常不需要累积）
max_epochs = 2                    # 训练轮数
lr = 4e-5                         # 学习率（微调阶段学习率较低）
save_steps = 2000                 # 保存频率
max_norm = 1.0                    # 梯度裁剪
warmup_ratio = 0.03               # Warmup比例

# 模型冻结配置（Stage 3通常不冻结）
freeze_llm = False                # 不冻结LLM
freeze_visual_encoder = False     # 不冻结Visual Encoder
freeze_segmentor_encoder = False # 不冻结SAM Encoder
use_dual_encoder = True           # 使用双编码器
use_vision_sampler = True         # 使用视觉采样器

# 特殊token
special_tokens = ["<SEG>", "<p>", "</p>"]
cond_type = "phrase"              # 条件类型: "phrase", "cls", "all"
```

### 3.3 训练数据配置
Stage 3需要多种分割任务的数据，包括：
- **通用分割数据**: `./datas/gen_seg_data/`
- **指代分割数据**: `./datas/ref_seg_data/`
- **推理分割数据**: `./datas/rea_seg_data/`
- **开放词汇分割数据**: `./datas/ov_seg_data/`
- **视觉引导分割数据**: `./datas/vgd_seg_data/`
- **交互式分割数据**: `./datas/inter_seg_data/`
- **GCG分割数据**: `./datas/gcg_seg_data/`

### 3.4 训练命令
```bash
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/

# 方法1: 使用run.sh脚本
bash runs/run.sh --modes train \
    --config xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune.py

# 方法2: 直接使用训练脚本
python -m xtuner.cli.train \
    xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune.py \
    --deepspeed deepspeed_configs/ds_config_zero2.json
```

### 3.5 第三阶段输出
- **检查点保存位置**: `wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune/pytorch_model.bin`
- **日志位置**: `wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune/train-*.log`

### 3.6 注意事项
1. **确保前两个阶段权重存在**: 训练前检查`s1_pretrained_pth`和`s2_pretrained_pth`路径
2. **数据准备**: 确保所有分割任务的数据都已准备好
3. **显存需求**: Stage 3需要最多显存，建议使用Deepspeed Zero2或Zero3
4. **训练时间**: Stage 3训练时间最长，建议监控训练进度

---

## 评测代码

### 4.1 第一阶段评测
**评测脚本**: `xsam/xsam/tools/validate_xsam_s1.py`

**使用方法**:
```bash
python xsam/xsam/tools/validate_xsam_s1.py \
    xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s1_seg_finetune/xsam_sota_s1_finetune.py \
    --checkpoint /path/to/stage1/checkpoint.pth \
    --output-dir /path/to/output/dir \
    --seed 42
```

### 4.2 第二阶段和第三阶段评测
**评测脚本**: `xsam/xsam/tools/eval.py`

#### 4.2.1 分割任务评测
```bash
cd /mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/

# 评测所有分割任务
bash runs/run.sh --modes segeval \
    --config xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune.py \
    --work-dir ./wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune
```

#### 4.2.2 视觉语言模型评测
```bash
# 评测所有VLM任务
bash runs/run.sh --modes vlmeval \
    --config xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune.py \
    --work-dir ./wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune
```

#### 4.2.3 直接使用评测脚本
```bash
python xsam/xsam/tools/eval.py \
    xsam/xsam/configs/xsam/phi3_mini_4k_instruct_siglip2_so400m_p14_384/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune.py \
    --work-dir ./wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune \
    --pth_model ./wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune/pytorch_model.bin
```

### 4.3 评测任务类型
Stage 3支持以下评测任务：

1. **通用分割 (Generic Segmentation)**
   - Panoptic Segmentation
   - Semantic Segmentation
   - Instance Segmentation

2. **指代分割 (Referring Segmentation)**
   - RefCOCO
   - RefCOCO+
   - RefCOCOg

3. **推理分割 (Reasoning Segmentation)**
   - LISA数据集

4. **开放词汇分割 (Open-Vocabulary Segmentation)**
   - ADE20K
   - Pascal Context

5. **视觉引导分割 (Visual-Guided Segmentation)**
   - Point prompts
   - Scribble prompts
   - Box prompts
   - Mask prompts

6. **交互式分割 (Interactive Segmentation)**
   - Point prompts
   - Scribble prompts
   - Box prompts
   - Mask prompts

7. **GCG分割 (Grounding Caption Generation Segmentation)**

---

## 训练流程总结

### 完整训练流程
```
Stage 1: 视觉编码器+分割解码器预训练
  ├─ 输入: SAM Encoder + Mask2Former Decoder
  ├─ 数据: SOTA全景分割数据集
  ├─ 输出: s1_pretrained_pth
  └─ 时间: ~36 epochs

Stage 2: 多模态对齐训练
  ├─ 输入: Stage 1权重 + Visual Encoder + LLM
  ├─ 数据: LLaVA-Pretrain图像对话数据
  ├─ 输出: s2_pretrained_pth
  └─ 时间: ~1 epoch

Stage 3: 混合微调
  ├─ 输入: Stage 1权重 + Stage 2权重
  ├─ 数据: 多种分割任务数据混合
  ├─ 输出: s3_pretrained_pth (最终模型)
  └─ 时间: ~2 epochs
```

### 检查点路径
- Stage 1: `wkdrs/s1_seg_finetune/xsam_sam_large_m2f_e36_gpu16_seg_finetune/pytorch_model.bin`
- Stage 2: `wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain/pytorch_model.bin`
- Stage 3: `wkdrs/s3_mixed_finetune/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_m2f_gpu16_mixed_finetune/pytorch_model.bin`

---

## 常见问题

### Q1: Stage 2训练时提示找不到Stage 1权重？
**A**: 检查配置文件中的`s1_pretrained_pth`路径是否正确，确保Stage 1训练已完成并保存了checkpoint。

### Q2: Stage 3训练显存不足？
**A**: 
- 减少`batch_size`
- 增加`accumulative_counts`
- 使用Deepspeed Zero3
- 启用`use_activation_checkpointing`

### Q3: 如何查看训练进度？
**A**: 查看日志文件 `wkdrs/{stage_name}/{config_name}/train-*.log`

### Q4: 如何恢复训练？
**A**: 使用`--resume`参数：
```bash
python -m xtuner.cli.train \
    --config xxx.py \
    --resume ./wkdrs/xxx/pytorch_model.bin
```

---

## 联系与支持

如有问题，请查看：
1. X-SAM官方文档
2. 训练日志文件
3. GitHub Issues

祝训练顺利！🚀
