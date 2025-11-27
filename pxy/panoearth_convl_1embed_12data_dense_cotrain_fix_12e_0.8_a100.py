from mmengine.config import read_base
from torch.nn import GroupNorm, ReLU
from mmengine.dataset import DefaultSampler, RepeatDataset

from mmdet.models import BatchFixedSizePad, MSDeformAttnPixelDecoder, CrossEntropyLoss, \
    DiceLoss, MaskFormerFusionHead, FocalLoss
from mmdet.models.task_modules.assigners import HungarianAssigner, CrossEntropyLossCost, DiceCost
from mmdet.models.task_modules.samplers import MaskPseudoSampler

from seg.models.detectors import Mask2formerVideo
from seg.models.heads import Mask2FormerVideoHead
from seg.models.heads import Mask2FormerVideoHead_2ov
from seg.models.backbones import OpenCLIPBackbone

from seg.models.data_preprocessor import OVSAMVideoSegDataPreprocessor

from seg.models.data_preprocessor import OVSAMDataPreprocessor

from seg.models.utils import NO_OBJ
from seg.models.task_modules.cost import FlexibleClassificationCost
from seg.datasets.concat_dataset import ConcatOVDataset
from seg.datasets.samplers.batch_sampler import VideoSegAspectRatioBatchSampler
from mmdet.datasets import AspectRatioBatchSampler

with read_base():
    from .._base_.default_runtime import *
    from .._base_.datasets.coco_panoptic_landdiscover_lsj import *

    # from .._base_.datasets.coco_panoptic_landdiscover_loveda_lsj import train_dataloader as _coco_loveDA_train_loader
    # from .._base_.datasets.coco_panoptic_landdiscover_deepglobe_lsj import train_dataloader as _coco_deepglobe_train_loader
    # from .._base_.datasets.coco_panoptic_landdiscover_sota_lsj import train_dataloader as _coco_sota_train_loader
    # from .._base_.datasets.coco_panoptic_landdiscover_oem_lsj import train_dataloader as _coco_oem_train_loader
    # from .._base_.datasets.coco_panoptic_landdiscover_sior_lsj import train_dataloader as _coco_sior_train_loader

    from .._base_.datasets.coco_panoptic_loveda_train_val import train_dataloader as loveDA_train_loader
    from .._base_.datasets.coco_panoptic_sota_train_val import train_dataloader as sota_train_loader
    from .._base_.datasets.coco_panoptic_oem_train_val import train_dataloader as oem_train_loader
    from .._base_.datasets.coco_panoptic_sior_train_val import train_dataloader as sior_train_loader
    from .._base_.datasets.coco_panoptic_landdiscover_deepglobe_lsj import train_dataloader as deepglobe_train_loader
    
    from .._base_.datasets.coco_panoptic_bsb import  train_dataloader as bsb_train_dataloader
    from .._base_.datasets.coco_panoptic_ovrsiss_flair import  train_dataloader as flair_train_dataloader
    from .._base_.datasets.coco_panoptic_ovrsiss_floodnet import  train_dataloader as floodnet_train_dataloader
    from .._base_.datasets.coco_panoptic_ovrsiss_fast import  train_dataloader as fast_train_dataloader
    from .._base_.datasets.coco_panoptic_ovrsiss_postdam import  train_dataloader as potsdam_train_dataloader
    from .._base_.datasets.coco_panoptic_ovrsiss_vaihingen import train_dataloader as vaihingen_train_dataloader
    from .._base_.datasets.coco_panoptic_ovrsiss_isaid import train_dataloader as isaid_train_dataloader



    from .._base_.schedules.schedule_12e_a100 import *



    #from .._base_.schedules.schedule_100e import *

train_dataloader = dict(
    batch_size=8,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type=DefaultSampler, shuffle=True),
    batch_sampler=dict(type=AspectRatioBatchSampler),
    dataset=dict(
        type=ConcatOVDataset,
        data_tag=['coco','coco','coco','coco','coco','coco','coco','coco','coco','coco','coco','coco'],
        datasets=[
            dict(
                type=RepeatDataset,
                dataset=loveDA_train_loader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=deepglobe_train_loader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=oem_train_loader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=sota_train_loader.dataset,
                times=1,
            ),            
            dict(
                type=RepeatDataset,
                dataset=sior_train_loader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=bsb_train_dataloader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=floodnet_train_dataloader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=flair_train_dataloader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=vaihingen_train_dataloader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=isaid_train_dataloader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=potsdam_train_dataloader.dataset,
                times=1,
            ),
            dict(
                type=RepeatDataset,
                dataset=fast_train_dataloader.dataset,
                times=1,
            ),
            
            
        ],
    )
)

batch_augments = [
    dict(
        type=BatchFixedSizePad,
        size=(image_size[1], image_size[0]),
        img_pad_value=0,
        pad_mask=True,
        mask_pad_value=0,
        pad_seg=True,
        seg_pad_value=NO_OBJ
    )
]
data_preprocessor = dict(
    type=OVSAMDataPreprocessor,
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_size_divisor=32,
    pad_mask=True,
    mask_pad_value=0,
    pad_seg=True,
    seg_pad_value=NO_OBJ,
    batch_augments=batch_augments,
    #use_det=True,
    use_point_pseudo_box=True,
    num_proposals=50,
)

num_things_classes = 84
num_stuff_classes = 27
num_classes = num_things_classes + num_stuff_classes
model = dict(
    type=Mask2formerVideo,
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type=OpenCLIPBackbone,
        model_name='convnext_large_d_320',
        fix=True,
        init_cfg=dict(
            type='clip_pretrain',
            checkpoint='checkpoint/convnext_large_d_320/open_clip_pytorch_model.bin'
        )
    ),
    panoptic_head=dict(
        init_cfg=dict(
            type='Pretrained',
            checkpoint='./models/omg_seg_convl.pth',
            prefix='panoptic_head.'
        ),
        type=Mask2FormerVideoHead,
        sphere_cls=True,
        #ov_classifier_name='/mnt/mnt-llm-a100/pxy/pxy/OMG-Seg/embd/ViT-L-14_CocoPanopticOVLandDiscoverDataset',
        ov_classifier_name='embd/convnext_large_d_320_Concat_12data_84things_27stuff',
        rs_classifier_name = 'embd/ViT-L-14_Concat_12data_84things_27stuff',
        logit=None,
        in_channels=[192, 384, 768, 1536],  # pass to pixel_decoder inside
        strides=[4, 8, 16, 32],
        # in_channels=[1024, 1024, 1024, 1024],  # pass to pixel_decoder inside
        # strides=[16, 16, 16, 16],
        feat_channels=256,
        out_channels=256,
        num_things_classes=num_things_classes,
        num_stuff_classes=num_stuff_classes,
        num_queries=300,
        num_transformer_feat_level=3,
        pixel_decoder=dict(
            type=MSDeformAttnPixelDecoder,
            num_outs=3,
            norm_cfg=dict(type=GroupNorm, num_groups=32),
            act_cfg=dict(type=ReLU),
            encoder=dict(  # DeformableDetrTransformerEncoder
                num_layers=6,
                layer_cfg=dict(  # DeformableDetrTransformerEncoderLayer
                    self_attn_cfg=dict(  # MultiScaleDeformableAttention
                        embed_dims=256,
                        num_heads=8,
                        num_levels=3,
                        num_points=4,
                        dropout=0.0,
                        batch_first=True),
                    ffn_cfg=dict(
                        embed_dims=256,
                        feedforward_channels=1024,
                        num_fcs=2,
                        ffn_drop=0.0,
                        act_cfg=dict(type=ReLU, inplace=True)))),
            positional_encoding=dict(num_feats=128, normalize=True)),
        enforce_decoder_input_project=False,
        positional_encoding=dict(num_feats=128, normalize=True),
        transformer_decoder=dict(  # Mask2FormerTransformerDecoder
            return_intermediate=True,
            num_layers=9,
            layer_cfg=dict(  # Mask2FormerTransformerDecoderLayer
                self_attn_cfg=dict(  # MultiheadAttention
                    embed_dims=256,
                    num_heads=8,
                    dropout=0.0,
                    batch_first=True),
                cross_attn_cfg=dict(  # MultiheadAttention
                    embed_dims=256,
                    num_heads=8,
                    dropout=0.0,
                    batch_first=True),
                ffn_cfg=dict(
                    embed_dims=256,
                    feedforward_channels=2048,
                    num_fcs=2,
                    ffn_drop=0.0,
                    act_cfg=dict(type='ReLU', inplace=True))),
            init_cfg=None),
        loss_cls=dict(
            type=CrossEntropyLoss,
            use_sigmoid=False,
            loss_weight=2.0,
            reduction='mean',
            class_weight=[1.0] * num_classes + [0.1]),
        loss_mask=dict(
            type=CrossEntropyLoss,
            use_sigmoid=True,
            reduction='mean',
            loss_weight=5.0),
        loss_dice=dict(
            type=DiceLoss,
            use_sigmoid=True,
            activate=True,
            reduction='mean',
            naive_dice=True,
            eps=1.0,
            loss_weight=5.0),
        loss_iou=dict(
            type=FocalLoss,
            use_sigmoid=True,
            loss_weight=2.0,
            reduction='mean')
    ),
    panoptic_fusion_head=dict(
        type=MaskFormerFusionHead,
        num_things_classes=num_things_classes,
        num_stuff_classes=num_stuff_classes,
        loss_panoptic=None,
        init_cfg=None),
    train_cfg=dict(
        num_points=12544,
        oversample_ratio=3.0,
        importance_sample_ratio=0.75,
        assigner=dict(
            type=HungarianAssigner,
            match_costs=[
                dict(type=FlexibleClassificationCost, weight=2.0),
                dict(type=CrossEntropyLossCost, weight=5.0, use_sigmoid=True),
                dict(type=DiceCost, weight=5.0, pred_act=True, eps=1.0)
            ]),
        sampler=dict(type=MaskPseudoSampler)),
    test_cfg=dict(
        panoptic_on=True,
        # For now, the dataset does not support
        # evaluating semantic segmentation metric.
        semantic_on=True,
        instance_on=True,
        # max_per_image is for instance segmentation.
        max_per_image=200,
        iou_thr=0.5,
        # In Mask2Former's panoptic postprocessing,
        # it will filter mask area where score is less than 0.5 .
        filter_low_score=False),
)

val_dataloader = None
val_evaluator = None
val_cfg = None
