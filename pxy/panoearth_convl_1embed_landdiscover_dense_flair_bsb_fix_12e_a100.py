_coco_deepglobe_train_loader = dict(
    batch_sampler=dict(
        type=
        'seg.datasets.samplers.batch_sampler.VideoSegAspectRatioBatchSampler'),
    batch_size=2,
    dataset=dict(
        ann_file='gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
        backend_args=None,
        data_prefix=dict(
            img='img/', seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
        data_root='../data/landdiscover_panoptic/train/deepglobe/',
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=[
            dict(
                backend_args=None,
                to_float32=True,
                type='mmcv.transforms.LoadImageFromFile'),
            dict(
                backend_args=None,
                type='seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                with_bbox=True,
                with_mask=True,
                with_seg=True),
            dict(prob=0.5, type='mmdet.datasets.transforms.RandomFlip'),
            dict(scale=(
                512,
                512,
            ), type='mmdet.datasets.transforms.Resize'),
            dict(type='mmdet.datasets.transforms.PackDetInputs'),
        ],
        type=
        'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
_coco_loveDA_train_loader = dict(
    batch_sampler=dict(
        type=
        'seg.datasets.samplers.batch_sampler.VideoSegAspectRatioBatchSampler'),
    batch_size=2,
    dataset=dict(
        ann_file='gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
        backend_args=None,
        data_prefix=dict(
            img='img/', seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
        data_root='../data/landdiscover_panoptic/train/loveDA/',
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=[
            dict(
                backend_args=None,
                to_float32=True,
                type='mmcv.transforms.LoadImageFromFile'),
            dict(
                backend_args=None,
                type='seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                with_bbox=True,
                with_mask=True,
                with_seg=True),
            dict(prob=0.5, type='mmdet.datasets.transforms.RandomFlip'),
            dict(scale=(
                512,
                512,
            ), type='mmdet.datasets.transforms.Resize'),
            dict(type='mmdet.datasets.transforms.PackDetInputs'),
        ],
        type=
        'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
_coco_oem_train_loader = dict(
    batch_sampler=dict(
        type=
        'seg.datasets.samplers.batch_sampler.VideoSegAspectRatioBatchSampler'),
    batch_size=2,
    dataset=dict(
        ann_file='gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
        backend_args=None,
        data_prefix=dict(
            img='img/', seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
        data_root='../data/landdiscover_panoptic/train/OEM/',
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=[
            dict(
                backend_args=None,
                to_float32=True,
                type='mmcv.transforms.LoadImageFromFile'),
            dict(
                backend_args=None,
                type='seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                with_bbox=True,
                with_mask=True,
                with_seg=True),
            dict(prob=0.5, type='mmdet.datasets.transforms.RandomFlip'),
            dict(scale=(
                512,
                512,
            ), type='mmdet.datasets.transforms.Resize'),
            dict(type='mmdet.datasets.transforms.PackDetInputs'),
        ],
        type=
        'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
_coco_sior_train_loader = dict(
    batch_sampler=dict(
        type=
        'seg.datasets.samplers.batch_sampler.VideoSegAspectRatioBatchSampler'),
    batch_size=2,
    dataset=dict(
        ann_file='gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
        backend_args=None,
        data_prefix=dict(
            img='img_iccp_fixed/',
            seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
        data_root='../data/landdiscover_panoptic/train/SIOR/',
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=[
            dict(
                backend_args=None,
                to_float32=True,
                type='mmcv.transforms.LoadImageFromFile'),
            dict(
                backend_args=None,
                type='seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                with_bbox=True,
                with_mask=True,
                with_seg=True),
            dict(prob=0.5, type='mmdet.datasets.transforms.RandomFlip'),
            dict(scale=(
                512,
                512,
            ), type='mmdet.datasets.transforms.Resize'),
            dict(
                by_box=False,
                by_mask=True,
                min_gt_mask_area=4,
                type='seg.datasets.pipelines.loading.FilterAnnotationsHB'),
            dict(type='mmdet.datasets.transforms.PackDetInputs'),
        ],
        type=
        'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
_coco_sota_train_loader = dict(
    batch_sampler=dict(
        type=
        'seg.datasets.samplers.batch_sampler.VideoSegAspectRatioBatchSampler'),
    batch_size=2,
    dataset=dict(
        ann_file='gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
        backend_args=None,
        data_prefix=dict(
            img='img/', seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
        data_root='../data/landdiscover_panoptic/train/SOTA/',
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=[
            dict(
                backend_args=None,
                to_float32=True,
                type='mmcv.transforms.LoadImageFromFile'),
            dict(
                backend_args=None,
                type='seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                with_bbox=True,
                with_mask=True,
                with_seg=True),
            dict(prob=0.5, type='mmdet.datasets.transforms.RandomFlip'),
            dict(scale=(
                512,
                512,
            ), type='mmdet.datasets.transforms.Resize'),
            dict(
                by_box=False,
                by_mask=True,
                min_gt_mask_area=4,
                type='seg.datasets.pipelines.loading.FilterAnnotationsHB'),
            dict(type='mmdet.datasets.transforms.PackDetInputs'),
        ],
        type=
        'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
_embed_multi = dict(decay_mult=0.0, lr_mult=1.0)
auto_scale_lr = dict(base_batch_size=64, enable=True)
backend_args = None
batch_augments = [
    dict(
        img_pad_value=0,
        mask_pad_value=0,
        pad_mask=True,
        pad_seg=True,
        seg_pad_value='seg.models.utils.NO_OBJ',
        size=(
            512,
            512,
        ),
        type='mmdet.models.BatchFixedSizePad'),
]
bsb_train_dataloader = dict(
    batch_sampler=dict(type='mmdet.datasets.AspectRatioBatchSampler'),
    batch_size=2,
    dataset=dict(
        ann_file=
        'coco_panoptic_train_colormap_resort/annotations/panoptic_train.json',
        backend_args=None,
        data_prefix=dict(
            img='image_train/',
            seg='coco_panoptic_train_colormap_resort/panoptic_rgb_ids/'),
        data_root='../data/bsb_dataset/',
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=[
            dict(
                backend_args=None,
                to_float32=True,
                type='mmcv.transforms.LoadImageFromFile'),
            dict(
                backend_args=None,
                type='seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                with_bbox=True,
                with_mask=True,
                with_seg=True),
            dict(prob=0.5, type='mmdet.datasets.transforms.RandomFlip'),
            dict(scale=(
                512,
                512,
            ), type='mmdet.datasets.transforms.Resize'),
            dict(type='mmdet.datasets.transforms.PackDetInputs'),
        ],
        type='seg.datasets.coco_ov_bsb.CocoPanopticOVBSBDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
data_preprocessor = dict(
    batch_augments=[
        dict(
            img_pad_value=0,
            mask_pad_value=0,
            pad_mask=True,
            pad_seg=True,
            seg_pad_value='seg.models.utils.NO_OBJ',
            size=(
                512,
                512,
            ),
            type='mmdet.models.BatchFixedSizePad'),
    ],
    bgr_to_rgb=True,
    mask_pad_value=0,
    mean=[
        123.675,
        116.28,
        103.53,
    ],
    num_proposals=50,
    pad_mask=True,
    pad_seg=True,
    pad_size_divisor=32,
    seg_pad_value='seg.models.utils.NO_OBJ',
    std=[
        58.395,
        57.12,
        57.375,
    ],
    type='seg.models.data_preprocessor.OVSAMDataPreprocessor',
    use_point_pseudo_box=True)
data_root = '../data/landdiscover_panoptic/train/loveDA/'
default_hooks = dict(
    checkpoint=dict(
        interval=1,
        max_keep_ckpts=12,
        rule='greater',
        save_best='auto',
        type='mmengine.hooks.CheckpointHook'),
    logger=dict(interval=50, type='mmengine.hooks.LoggerHook'),
    param_scheduler=dict(type='mmengine.hooks.ParamSchedulerHook'),
    sampler_seed=dict(type='mmengine.hooks.DistSamplerSeedHook'),
    timer=dict(type='mmengine.hooks.IterTimerHook'),
    visualization=dict(type='mmdet.engine.hooks.DetVisualizationHook'))
default_scope = None
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
flair_train_dataloader = dict(
    batch_sampler=dict(type='mmdet.datasets.AspectRatioBatchSampler'),
    batch_size=2,
    dataset=dict(
        ann_file='gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
        backend_args=None,
        data_prefix=dict(
            img='images/', seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
        data_root='../data/OVRSISS_test/FLAIR_test/',
        filter_cfg=dict(filter_empty_gt=False, min_size=32),
        pipeline=[
            dict(
                backend_args=None,
                to_float32=True,
                type='mmcv.transforms.LoadImageFromFile'),
            dict(
                backend_args=None,
                type='seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                with_bbox=True,
                with_mask=True,
                with_seg=True),
            dict(prob=0.5, type='mmdet.datasets.transforms.RandomFlip'),
            dict(scale=(
                512,
                512,
            ), type='mmdet.datasets.transforms.Resize'),
            dict(type='mmdet.datasets.transforms.PackDetInputs'),
        ],
        type='seg.datasets.coco_ov_flair.CocoPanopticOVFlairDataset'),
    num_workers=2,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
image_size = (
    512,
    512,
)
launcher = 'pytorch'
load_from = None
log_level = 'INFO'
log_processor = dict(
    by_epoch=True, type='mmengine.runner.LogProcessor', window_size=50)
model = dict(
    backbone=dict(
        fix=True,
        init_cfg=dict(
            checkpoint=
            'checkpoint/convnext_large_d_320/open_clip_pytorch_model.bin',
            type='clip_pretrain'),
        model_name='convnext_large_d_320',
        type='seg.models.backbones.OpenCLIPBackbone'),
    data_preprocessor=dict(
        batch_augments=[
            dict(
                img_pad_value=0,
                mask_pad_value=0,
                pad_mask=True,
                pad_seg=True,
                seg_pad_value='seg.models.utils.NO_OBJ',
                size=(
                    512,
                    512,
                ),
                type='mmdet.models.BatchFixedSizePad'),
        ],
        bgr_to_rgb=True,
        mask_pad_value=0,
        mean=[
            123.675,
            116.28,
            103.53,
        ],
        num_proposals=50,
        pad_mask=True,
        pad_seg=True,
        pad_size_divisor=32,
        seg_pad_value='seg.models.utils.NO_OBJ',
        std=[
            58.395,
            57.12,
            57.375,
        ],
        type='seg.models.data_preprocessor.OVSAMDataPreprocessor',
        use_point_pseudo_box=True),
    panoptic_fusion_head=dict(
        init_cfg=None,
        loss_panoptic=None,
        num_stuff_classes=23,
        num_things_classes=39,
        type='mmdet.models.MaskFormerFusionHead'),
    panoptic_head=dict(
        enforce_decoder_input_project=False,
        feat_channels=256,
        in_channels=[
            192,
            384,
            768,
            1536,
        ],
        init_cfg=dict(
            checkpoint='./models/omg_seg_convl.pth',
            prefix='panoptic_head.',
            type='Pretrained'),
        logit=None,
        loss_cls=dict(
            class_weight=[
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                0.1,
            ],
            loss_weight=2.0,
            reduction='mean',
            type='mmdet.models.CrossEntropyLoss',
            use_sigmoid=False),
        loss_dice=dict(
            activate=True,
            eps=1.0,
            loss_weight=5.0,
            naive_dice=True,
            reduction='mean',
            type='mmdet.models.DiceLoss',
            use_sigmoid=True),
        loss_iou=dict(
            loss_weight=2.0,
            reduction='mean',
            type='mmdet.models.FocalLoss',
            use_sigmoid=True),
        loss_mask=dict(
            loss_weight=5.0,
            reduction='mean',
            type='mmdet.models.CrossEntropyLoss',
            use_sigmoid=True),
        num_queries=300,
        num_stuff_classes=23,
        num_things_classes=39,
        num_transformer_feat_level=3,
        out_channels=256,
        ov_classifier_name=
        'embd/convnext_large_d_320_Concat_7data_39things_23stuff_landdiscover_bsb_flair',
        pixel_decoder=dict(
            act_cfg=dict(type='torch.nn.ReLU'),
            encoder=dict(
                layer_cfg=dict(
                    ffn_cfg=dict(
                        act_cfg=dict(inplace=True, type='torch.nn.ReLU'),
                        embed_dims=256,
                        feedforward_channels=1024,
                        ffn_drop=0.0,
                        num_fcs=2),
                    self_attn_cfg=dict(
                        batch_first=True,
                        dropout=0.0,
                        embed_dims=256,
                        num_heads=8,
                        num_levels=3,
                        num_points=4)),
                num_layers=6),
            norm_cfg=dict(num_groups=32, type='torch.nn.GroupNorm'),
            num_outs=3,
            positional_encoding=dict(normalize=True, num_feats=128),
            type='mmdet.models.MSDeformAttnPixelDecoder'),
        positional_encoding=dict(normalize=True, num_feats=128),
        rs_classifier_name=
        'embd/ViT-L-14_Concat_7data_39things_23stuff_landdiscover_bsb_flair',
        sphere_cls=True,
        strides=[
            4,
            8,
            16,
            32,
        ],
        transformer_decoder=dict(
            init_cfg=None,
            layer_cfg=dict(
                cross_attn_cfg=dict(
                    batch_first=True, dropout=0.0, embed_dims=256,
                    num_heads=8),
                ffn_cfg=dict(
                    act_cfg=dict(inplace=True, type='ReLU'),
                    embed_dims=256,
                    feedforward_channels=2048,
                    ffn_drop=0.0,
                    num_fcs=2),
                self_attn_cfg=dict(
                    batch_first=True, dropout=0.0, embed_dims=256,
                    num_heads=8)),
            num_layers=9,
            return_intermediate=True),
        type='seg.models.heads.Mask2FormerVideoHead'),
    test_cfg=dict(
        filter_low_score=False,
        instance_on=True,
        iou_thr=0.5,
        max_per_image=200,
        panoptic_on=True,
        semantic_on=True),
    train_cfg=dict(
        assigner=dict(
            match_costs=[
                dict(
                    type=
                    'seg.models.task_modules.cost.FlexibleClassificationCost',
                    weight=2.0),
                dict(
                    type=
                    'mmdet.models.task_modules.assigners.CrossEntropyLossCost',
                    use_sigmoid=True,
                    weight=5.0),
                dict(
                    eps=1.0,
                    pred_act=True,
                    type='mmdet.models.task_modules.assigners.DiceCost',
                    weight=5.0),
            ],
            type='mmdet.models.task_modules.assigners.HungarianAssigner'),
        importance_sample_ratio=0.75,
        num_points=12544,
        oversample_ratio=3.0,
        sampler=dict(
            type='mmdet.models.task_modules.samplers.MaskPseudoSampler')),
    type='seg.models.detectors.Mask2formerVideo')
num_classes = 62
num_stuff_classes = 23
num_things_classes = 39
optim_wrapper = dict(
    clip_grad=dict(max_norm=0.01, norm_type=2),
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ),
        eps=1e-08,
        lr=0.0001,
        type='torch.optim.AdamW',
        weight_decay=0.05),
    paramwise_cfg=dict(
        custom_keys=dict(
            backbone=dict(decay_mult=1.0, lr_mult=0.1),
            level_embed=dict(decay_mult=0.0, lr_mult=1.0),
            query_embed=dict(decay_mult=0.0, lr_mult=1.0),
            query_feat=dict(decay_mult=0.0, lr_mult=1.0)),
        norm_decay_mult=0.0),
    type='mmengine.optim.OptimWrapper')
param_scheduler = [
    dict(
        begin=0,
        by_epoch=False,
        end=500,
        start_factor=0.001,
        type='mmengine.optim.LinearLR'),
    dict(
        begin=0,
        by_epoch=True,
        end=12,
        gamma=0.1,
        milestones=[
            8,
            11,
        ],
        type='mmengine.optim.MultiStepLR'),
]
randomness = dict(seed=42)
resume = False
test_cfg = dict(type='mmengine.runner.TestLoop')
test_dataloader = dict(
    batch_size=8,
    dataset=dict(
        ann_file='gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
        backend_args=None,
        data_prefix=dict(
            img='img/',
            seg='gt_remap_panoptic_coco/panoptic_rgb_ids/',
            seg_map_path='gt_remap_panoptic_coco/panoptic_semseg_annotations/'
        ),
        data_root='../data/landdiscover_panoptic/train/loveDA/',
        pipeline=[
            dict(backend_args=None, type='mmcv.transforms.LoadImageFromFile'),
            dict(
                keep_ratio=True,
                scale=(
                    512,
                    512,
                ),
                type='mmdet.datasets.transforms.Resize'),
            dict(
                backend_args=None,
                type='mmdet.datasets.transforms.LoadPanopticAnnotations'),
            dict(
                meta_keys=(
                    'img_id',
                    'img_path',
                    'ori_shape',
                    'img_shape',
                    'scale_factor',
                ),
                type='mmdet.datasets.transforms.PackDetInputs'),
        ],
        test_mode=True,
        type=
        'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'),
    drop_last=False,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=False, type='mmengine.dataset.DefaultSampler'))
test_evaluator = [
    dict(
        ann_file=
        '../data/landdiscover_panoptic/train/loveDA/gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
        backend_args=None,
        classwise=True,
        seg_prefix=
        '../data/landdiscover_panoptic/train/loveDA/gt_remap_panoptic_coco/panoptic_rgb_ids/',
        type='mmdet.evaluation.CocoPanopticMetric'),
    dict(
        ann_file=
        '../data/landdiscover_panoptic/train/loveDA/gt_remap_panoptic_coco/annotations/instance_annotations.json',
        backend_args=None,
        classwise=True,
        metric=[
            'segm',
            'bbox',
        ],
        type='mmdet.evaluation.CocoMetric'),
    dict(
        backend_args=None,
        iou_metrics=[
            'mIoU',
            'mDice',
            'mFscore',
        ],
        type='mmdet.evaluation.SemSegMetric'),
]
test_pipeline = [
    dict(backend_args=None, type='mmcv.transforms.LoadImageFromFile'),
    dict(
        keep_ratio=True,
        scale=(
            512,
            512,
        ),
        type='mmdet.datasets.transforms.Resize'),
    dict(
        backend_args=None,
        type='mmdet.datasets.transforms.LoadPanopticAnnotations'),
    dict(
        meta_keys=(
            'img_id',
            'img_path',
            'ori_shape',
            'img_shape',
            'scale_factor',
        ),
        type='mmdet.datasets.transforms.PackDetInputs'),
]
train_cfg = dict(
    max_epochs=12, type='mmengine.runner.EpochBasedTrainLoop', val_interval=1)
train_dataloader = dict(
    batch_sampler=dict(type='mmdet.datasets.AspectRatioBatchSampler'),
    batch_size=8,
    dataset=dict(
        data_tag=[
            'coco',
            'coco',
            'coco',
            'coco',
            'coco',
            'coco',
            'coco',
        ],
        datasets=[
            dict(
                dataset=dict(
                    ann_file=
                    'gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
                    backend_args=None,
                    data_prefix=dict(
                        img='img/',
                        seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
                    data_root='../data/landdiscover_panoptic/train/loveDA/',
                    filter_cfg=dict(filter_empty_gt=False, min_size=32),
                    pipeline=[
                        dict(
                            backend_args=None,
                            to_float32=True,
                            type='mmcv.transforms.LoadImageFromFile'),
                        dict(
                            backend_args=None,
                            type=
                            'seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                            with_bbox=True,
                            with_mask=True,
                            with_seg=True),
                        dict(
                            prob=0.5,
                            type='mmdet.datasets.transforms.RandomFlip'),
                        dict(
                            scale=(
                                512,
                                512,
                            ),
                            type='mmdet.datasets.transforms.Resize'),
                        dict(type='mmdet.datasets.transforms.PackDetInputs'),
                    ],
                    type=
                    'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'
                ),
                times=1,
                type='mmengine.dataset.RepeatDataset'),
            dict(
                dataset=dict(
                    ann_file=
                    'gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
                    backend_args=None,
                    data_prefix=dict(
                        img='img/',
                        seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
                    data_root='../data/landdiscover_panoptic/train/deepglobe/',
                    filter_cfg=dict(filter_empty_gt=False, min_size=32),
                    pipeline=[
                        dict(
                            backend_args=None,
                            to_float32=True,
                            type='mmcv.transforms.LoadImageFromFile'),
                        dict(
                            backend_args=None,
                            type=
                            'seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                            with_bbox=True,
                            with_mask=True,
                            with_seg=True),
                        dict(
                            prob=0.5,
                            type='mmdet.datasets.transforms.RandomFlip'),
                        dict(
                            scale=(
                                512,
                                512,
                            ),
                            type='mmdet.datasets.transforms.Resize'),
                        dict(type='mmdet.datasets.transforms.PackDetInputs'),
                    ],
                    type=
                    'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'
                ),
                times=1,
                type='mmengine.dataset.RepeatDataset'),
            dict(
                dataset=dict(
                    ann_file=
                    'gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
                    backend_args=None,
                    data_prefix=dict(
                        img='img/',
                        seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
                    data_root='../data/landdiscover_panoptic/train/OEM/',
                    filter_cfg=dict(filter_empty_gt=False, min_size=32),
                    pipeline=[
                        dict(
                            backend_args=None,
                            to_float32=True,
                            type='mmcv.transforms.LoadImageFromFile'),
                        dict(
                            backend_args=None,
                            type=
                            'seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                            with_bbox=True,
                            with_mask=True,
                            with_seg=True),
                        dict(
                            prob=0.5,
                            type='mmdet.datasets.transforms.RandomFlip'),
                        dict(
                            scale=(
                                512,
                                512,
                            ),
                            type='mmdet.datasets.transforms.Resize'),
                        dict(type='mmdet.datasets.transforms.PackDetInputs'),
                    ],
                    type=
                    'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'
                ),
                times=1,
                type='mmengine.dataset.RepeatDataset'),
            dict(
                dataset=dict(
                    ann_file=
                    'gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
                    backend_args=None,
                    data_prefix=dict(
                        img='img/',
                        seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
                    data_root='../data/landdiscover_panoptic/train/SOTA/',
                    filter_cfg=dict(filter_empty_gt=False, min_size=32),
                    pipeline=[
                        dict(
                            backend_args=None,
                            to_float32=True,
                            type='mmcv.transforms.LoadImageFromFile'),
                        dict(
                            backend_args=None,
                            type=
                            'seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                            with_bbox=True,
                            with_mask=True,
                            with_seg=True),
                        dict(
                            prob=0.5,
                            type='mmdet.datasets.transforms.RandomFlip'),
                        dict(
                            scale=(
                                512,
                                512,
                            ),
                            type='mmdet.datasets.transforms.Resize'),
                        dict(
                            by_box=False,
                            by_mask=True,
                            min_gt_mask_area=4,
                            type=
                            'seg.datasets.pipelines.loading.FilterAnnotationsHB'
                        ),
                        dict(type='mmdet.datasets.transforms.PackDetInputs'),
                    ],
                    type=
                    'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'
                ),
                times=1,
                type='mmengine.dataset.RepeatDataset'),
            dict(
                dataset=dict(
                    ann_file=
                    'gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
                    backend_args=None,
                    data_prefix=dict(
                        img='img_iccp_fixed/',
                        seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
                    data_root='../data/landdiscover_panoptic/train/SIOR/',
                    filter_cfg=dict(filter_empty_gt=False, min_size=32),
                    pipeline=[
                        dict(
                            backend_args=None,
                            to_float32=True,
                            type='mmcv.transforms.LoadImageFromFile'),
                        dict(
                            backend_args=None,
                            type=
                            'seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                            with_bbox=True,
                            with_mask=True,
                            with_seg=True),
                        dict(
                            prob=0.5,
                            type='mmdet.datasets.transforms.RandomFlip'),
                        dict(
                            scale=(
                                512,
                                512,
                            ),
                            type='mmdet.datasets.transforms.Resize'),
                        dict(
                            by_box=False,
                            by_mask=True,
                            min_gt_mask_area=4,
                            type=
                            'seg.datasets.pipelines.loading.FilterAnnotationsHB'
                        ),
                        dict(type='mmdet.datasets.transforms.PackDetInputs'),
                    ],
                    type=
                    'seg.datasets.coco_ov_landdiscover.CocoPanopticOVLandDiscoverDataset'
                ),
                times=1,
                type='mmengine.dataset.RepeatDataset'),
            dict(
                dataset=dict(
                    ann_file=
                    'coco_panoptic_train_colormap_resort/annotations/panoptic_train.json',
                    backend_args=None,
                    data_prefix=dict(
                        img='image_train/',
                        seg=
                        'coco_panoptic_train_colormap_resort/panoptic_rgb_ids/'
                    ),
                    data_root='../data/bsb_dataset/',
                    filter_cfg=dict(filter_empty_gt=True, min_size=32),
                    pipeline=[
                        dict(
                            backend_args=None,
                            to_float32=True,
                            type='mmcv.transforms.LoadImageFromFile'),
                        dict(
                            backend_args=None,
                            type=
                            'seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                            with_bbox=True,
                            with_mask=True,
                            with_seg=True),
                        dict(
                            prob=0.5,
                            type='mmdet.datasets.transforms.RandomFlip'),
                        dict(
                            scale=(
                                512,
                                512,
                            ),
                            type='mmdet.datasets.transforms.Resize'),
                        dict(type='mmdet.datasets.transforms.PackDetInputs'),
                    ],
                    type='seg.datasets.coco_ov_bsb.CocoPanopticOVBSBDataset'),
                times=1,
                type='mmengine.dataset.RepeatDataset'),
            dict(
                dataset=dict(
                    ann_file=
                    'gt_remap_panoptic_coco/annotations/panoptic_annotations.json',
                    backend_args=None,
                    data_prefix=dict(
                        img='images/',
                        seg='gt_remap_panoptic_coco/panoptic_rgb_ids/'),
                    data_root='../data/OVRSISS_test/FLAIR_test/',
                    filter_cfg=dict(filter_empty_gt=False, min_size=32),
                    pipeline=[
                        dict(
                            backend_args=None,
                            to_float32=True,
                            type='mmcv.transforms.LoadImageFromFile'),
                        dict(
                            backend_args=None,
                            type=
                            'seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
                            with_bbox=True,
                            with_mask=True,
                            with_seg=True),
                        dict(
                            prob=0.5,
                            type='mmdet.datasets.transforms.RandomFlip'),
                        dict(
                            scale=(
                                512,
                                512,
                            ),
                            type='mmdet.datasets.transforms.Resize'),
                        dict(type='mmdet.datasets.transforms.PackDetInputs'),
                    ],
                    type='seg.datasets.coco_ov_flair.CocoPanopticOVFlairDataset'
                ),
                times=1,
                type='mmengine.dataset.RepeatDataset'),
        ],
        type='seg.datasets.concat_dataset.ConcatOVDataset'),
    num_workers=4,
    persistent_workers=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
train_pipeline = [
    dict(
        backend_args=None,
        to_float32=True,
        type='mmcv.transforms.LoadImageFromFile'),
    dict(
        backend_args=None,
        type='seg.datasets.pipelines.loading.LoadPanopticAnnotationsHB',
        with_bbox=True,
        with_mask=True,
        with_seg=True),
    dict(prob=0.5, type='mmdet.datasets.transforms.RandomFlip'),
    dict(scale=(
        512,
        512,
    ), type='mmdet.datasets.transforms.Resize'),
    dict(type='mmdet.datasets.transforms.PackDetInputs'),
]
val_cfg = None
val_dataloader = None
val_evaluator = None
vis_backends = [
    dict(type='mmengine.visualization.LocalVisBackend'),
]
visualizer = dict(
    line_width=1,
    name='visualizer',
    type='mmdet.visualization.DetLocalVisualizer',
    vis_backends=[
        dict(type='mmengine.visualization.LocalVisBackend'),
    ])
work_dir = './work_dirs/panoearth_convl_1embed_landdiscover_dense_flair_bsb_fix_12e_a100'
