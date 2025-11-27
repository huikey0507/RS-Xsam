import torch
from xsam.dataset import ConcatDataset
from xsam.dataset.collate_fns import xsam_collate_fn
from xsam.dataset.map_fns import template_map_fn_factory
from xsam.engine.runners import TrainLoop
from xsam.model import XSamModel
from xsam.model.segmentors import XSegmentor
from xsam.model.segmentors.sam import SamModel
from xsam.model.segmentors.mask2former import Mask2FormerConfig, Mask2FormerModel
from xsam.dataset.process_fns import generic_seg_postprocess_fn

# 导入自定义数据集类
import sys
sys.path.append('/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/pxy/')
from xsam_sota_dataset import SotaLandCoverDataset

# 数据集配置
sota_dataset = dict(
    type="SotaLandCoverDataset",
    data_path="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/annotations/panoptic_annotations.json",
    panseg_map_folder="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/xsam_data/sota/panoptic_labels",
    task_name="panseg",
    data_name="sota_landcover",
    pad_image_to_square=True,
)

# 训练数据加载器
train_dataloader = dict(
    batch_size=4,
    num_workers=8,
    dataset=sota_dataset,
    sampler=dict(type="DefaultSampler", shuffle=True),
    collate_fn=dict(type=xsam_collate_fn),
)

# 模型配置
model = dict(
    type=XSamModel,
    freeze_segmentor_encoder=False,
    use_activation_checkpointing=False,
    postprocess_fn=generic_seg_postprocess_fn,
    connector_type="conv",
    seg_select_layers=[6, 12, 18, 24],
    connector_hidden_dim=512,
    connector_scale_factor=[4, 2, 1, 0.5],
    segmentor=dict(
        type=XSegmentor,
        encoder=dict(
            type=SamModel.from_pretrained,
            pretrained_model_name_or_path="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/sam-vit-large",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        ),
        decoder=dict(
            type=Mask2FormerModel._from_config,
            config=dict(
                type=Mask2FormerConfig.from_pretrained,
                pretrained_model_name_or_path="/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/mask2former-swin-large-coco-panoptic",
                use_backbone=False,
                feature_channels=[512, 1024, 2048],
                num_feature_levels=3,
                trust_remote_code=True,
            ),
            torch_dtype=torch.bfloat16,
        ),
        torch_dtype=torch.bfloat16,
        reinit_decoder=True,
        close_cls=True,
    ),
) 