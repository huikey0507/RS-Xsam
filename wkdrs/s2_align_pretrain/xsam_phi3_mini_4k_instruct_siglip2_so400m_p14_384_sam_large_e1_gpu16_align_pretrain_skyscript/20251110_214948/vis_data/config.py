SYSTEM = ''
accumulative_counts = 4
batch_size = 4
betas = (
    0.9,
    0.999,
)
code_dir = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain_skyscript/xsam/'
custom_hooks = [
    dict(
        display_params=True,
        module_names=[
            'llm',
            'visual_encoder',
            'projector',
            'segmentor.encoder',
        ],
        type='xsam.engine.hooks.ModelInfoHook'),
    dict(
        tokenizer=dict(
            padding_side='right',
            pretrained_model_name_or_path=
            '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/Phi-3-mini-4k-instruct',
            trust_remote_code=True,
            type='transformers.AutoTokenizer.from_pretrained'),
        type='xsam.engine.hooks.DatasetInfoHook'),
    dict(
        evaluation_images=
        '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain_skyscript/xsam/xsam/configs/xsam/images/llava_imgconv.jpg',
        evaluation_inputs=[
            'Can you describe this image in detail? Please elaborate in your response.',
        ],
        every_n_iters=2000,
        extra_image_processor=dict(
            ignore_index=0,
            pretrained_model_name_or_path=
            '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/sam-vit-large',
            trust_remote_code=True,
            type='xsam.dataset.processors.SamImageProcessor.from_pretrained'),
        image_processor=dict(
            pretrained_model_name_or_path=
            '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/siglip2-so400m-patch14-384',
            trust_remote_code=True,
            type='transformers.SiglipImageProcessor.from_pretrained'),
        prompt_template='xtuner.utils.PROMPT_TEMPLATE.phi3_chat',
        system='',
        tokenizer=dict(
            padding_side='right',
            pretrained_model_name_or_path=
            '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/Phi-3-mini-4k-instruct',
            trust_remote_code=True,
            type='transformers.AutoTokenizer.from_pretrained'),
        type='xsam.engine.hooks.EvaluateChatHook'),
    dict(clean_pth=False, type='xsam.engine.hooks.PTCheckpointHook'),
]
data_dir = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/datas/'
data_path = '/mnt_llm_A100_V1/datasets/Image-Captioning-Dataset/SkyScript/llava_format/skyscript_stratified_50pct.json'
dataloader_num_workers = 8
default_hooks = dict(
    checkpoint=dict(
        by_epoch=False,
        interval=2000,
        max_keep_ckpts=2,
        type='mmengine.hooks.CheckpointHook'),
    logger=dict(
        interval=10,
        log_metric_by_epoch=False,
        type='mmengine.hooks.LoggerHook'),
    param_scheduler=dict(type='mmengine.hooks.ParamSchedulerHook'),
    sampler_seed=dict(type='mmengine.hooks.DistSamplerSeedHook'),
    timer=dict(type='mmengine.hooks.IterTimerHook'))
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
evaluation_freq = 2000
evaluation_images = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain_skyscript/xsam/xsam/configs/xsam/images/llava_imgconv.jpg'
evaluation_inputs = [
    'Can you describe this image in detail? Please elaborate in your response.',
]
extra_image_processor = dict(
    ignore_index=0,
    pretrained_model_name_or_path=
    '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/sam-vit-large',
    trust_remote_code=True,
    type='xsam.dataset.processors.SamImageProcessor.from_pretrained')
ignore_label = 255
image_folder = '/mnt_llm_A100_V1/datasets/Image-Captioning-Dataset/SkyScript/images'
image_processor = dict(
    pretrained_model_name_or_path=
    '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/siglip2-so400m-patch14-384',
    trust_remote_code=True,
    type='transformers.SiglipImageProcessor.from_pretrained')
init_dir = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/'
launcher = 'pytorch'
llava_imgconv_dataset = dict(
    data_name='skyscript_imgconv',
    data_path=
    '/mnt_llm_A100_V1/datasets/Image-Captioning-Dataset/SkyScript/llava_format/skyscript_stratified_50pct.json',
    dataset_map_fn='xsam.dataset.map_fns.image_conv_map_fn',
    extra_image_processor=dict(
        ignore_index=0,
        pretrained_model_name_or_path=
        '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/sam-vit-large',
        trust_remote_code=True,
        type='xsam.dataset.processors.SamImageProcessor.from_pretrained'),
    image_folder=
    '/mnt_llm_A100_V1/datasets/Image-Captioning-Dataset/SkyScript/images',
    image_processor=dict(
        pretrained_model_name_or_path=
        '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/siglip2-so400m-patch14-384',
        trust_remote_code=True,
        type='transformers.SiglipImageProcessor.from_pretrained'),
    max_length=2319,
    pad_image_to_square=True,
    preprocess_text_data=False,
    task_name='imgconv',
    template_map_fn=dict(
        template='xtuner.utils.PROMPT_TEMPLATE.phi3_chat',
        type='xsam.dataset.map_fns.template_map_fn_factory'),
    tokenizer=dict(
        padding_side='right',
        pretrained_model_name_or_path=
        '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/Phi-3-mini-4k-instruct',
        trust_remote_code=True,
        type='transformers.AutoTokenizer.from_pretrained'),
    type='xsam.dataset.ImageConvDataset')
llm_name_or_path = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/Phi-3-mini-4k-instruct'
load_from = None
log_level = 'INFO'
log_processor = dict(
    by_epoch=False,
    mean_pattern='.*(loss|time|data_time|grad_norm|tflops).*',
    window_size=1)
logging_interval = 10
lr = 0.001
max_epochs = 1
max_length = 2319
max_norm = 1
model = dict(
    connector_hidden_dim=512,
    connector_scale_factor=[
        4,
        2,
        1,
        0.5,
    ],
    connector_type='conv',
    freeze_llm=True,
    freeze_segmentor_encoder=True,
    freeze_visual_encoder=True,
    llm=dict(
        attn_implementation='flash_attention_2',
        pretrained_model_name_or_path=
        '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/Phi-3-mini-4k-instruct',
        torch_dtype='torch.bfloat16',
        trust_remote_code=False,
        type='transformers.AutoModelForCausalLM.from_pretrained'),
    s1_pretrained_pth=
    '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/wkdrs3/s1_seg_finetune/xsam_sota_s1_finetune/iter_66000.pth/pytorch_model.bin',
    seg_select_layers=[
        6,
        12,
        18,
        24,
    ],
    segmentor=dict(
        drop_decoder=True,
        encoder=dict(
            pretrained_model_name_or_path=
            '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/sam-vit-large',
            torch_dtype='torch.bfloat16',
            trust_remote_code=True,
            type='xsam.model.segmentors.sam.SamModel.from_pretrained'),
        torch_dtype='torch.bfloat16',
        type='xsam.model.segmentors.XSegmentor'),
    tokenizer=dict(
        padding_side='right',
        pretrained_model_name_or_path=
        '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/Phi-3-mini-4k-instruct',
        trust_remote_code=True,
        type='transformers.AutoTokenizer.from_pretrained'),
    type='xsam.model.XSamModel',
    use_dual_encoder=True,
    visual_encoder=dict(
        pretrained_model_name_or_path=
        '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/siglip2-so400m-patch14-384',
        torch_dtype='torch.bfloat16',
        type='transformers.SiglipVisionModel.from_pretrained'))
optim_type = 'torch.optim.AdamW'
optim_wrapper = dict(
    optimizer=dict(
        betas=(
            0.9,
            0.999,
        ),
        lr=0.001,
        type='torch.optim.AdamW',
        weight_decay=0),
    paramwise_cfg=None,
    type='DeepSpeedOptimWrapper')
param_scheduler = [
    dict(
        begin=0,
        by_epoch=True,
        convert_to_iter_based=True,
        end=0.03,
        start_factor=1e-05,
        type='mmengine.optim.LinearLR'),
    dict(
        begin=0.03,
        by_epoch=True,
        convert_to_iter_based=True,
        end=1,
        eta_min=0.0,
        type='mmengine.optim.CosineAnnealingLR'),
]
prompt_template = 'xtuner.utils.PROMPT_TEMPLATE.phi3_chat'
randomness = dict(deterministic=False, seed=1024)
resume = False
runner_type = 'FlexibleRunner'
s1_pretrained_pth = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/wkdrs3/s1_seg_finetune/xsam_sota_s1_finetune/iter_66000.pth/pytorch_model.bin'
save_steps = 2000
save_total_limit = 2
seg_encoder_name_or_path = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/sam-vit-large'
strategy = dict(
    config=dict(
        bf16=dict(enabled=True),
        fp16=dict(enabled=False, initial_scale_power=16),
        gradient_accumulation_steps='auto',
        gradient_clipping='auto',
        train_micro_batch_size_per_gpu='auto',
        zero_allow_untested_optimizer=True,
        zero_force_ds_cpu_optimizer=False,
        zero_optimization=dict(overlap_comm=True, stage=2)),
    exclude_frozen_parameters=True,
    gradient_accumulation_steps=4,
    gradient_clipping=1,
    sequence_parallel_size=1,
    train_micro_batch_size_per_gpu=4,
    type='xtuner.engine.DeepSpeedStrategy')
tokenizer = dict(
    padding_side='right',
    pretrained_model_name_or_path=
    '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/Phi-3-mini-4k-instruct',
    trust_remote_code=True,
    type='transformers.AutoTokenizer.from_pretrained')
train_cfg = dict(max_epochs=1, type='xsam.engine.runners.TrainLoop')
train_dataloader = dict(
    batch_size=4,
    collate_fn=dict(type='xsam.dataset.collate_fns.xsam_collate_fn'),
    dataset=dict(
        data_name='skyscript_imgconv',
        data_path=
        '/mnt_llm_A100_V1/datasets/Image-Captioning-Dataset/SkyScript/llava_format/skyscript_stratified_50pct.json',
        dataset_map_fn='xsam.dataset.map_fns.image_conv_map_fn',
        extra_image_processor=dict(
            ignore_index=0,
            pretrained_model_name_or_path=
            '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/sam-vit-large',
            trust_remote_code=True,
            type='xsam.dataset.processors.SamImageProcessor.from_pretrained'),
        image_folder=
        '/mnt_llm_A100_V1/datasets/Image-Captioning-Dataset/SkyScript/images',
        image_processor=dict(
            pretrained_model_name_or_path=
            '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/siglip2-so400m-patch14-384',
            trust_remote_code=True,
            type='transformers.SiglipImageProcessor.from_pretrained'),
        max_length=2319,
        pad_image_to_square=True,
        preprocess_text_data=False,
        task_name='imgconv',
        template_map_fn=dict(
            template='xtuner.utils.PROMPT_TEMPLATE.phi3_chat',
            type='xsam.dataset.map_fns.template_map_fn_factory'),
        tokenizer=dict(
            padding_side='right',
            pretrained_model_name_or_path=
            '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/Phi-3-mini-4k-instruct',
            trust_remote_code=True,
            type='transformers.AutoTokenizer.from_pretrained'),
        type='xsam.dataset.ImageConvDataset'),
    num_workers=8,
    pin_memory=True,
    sampler=dict(shuffle=True, type='mmengine.dataset.DefaultSampler'))
visual_encoder_name_or_path = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/inits/siglip2-so400m-patch14-384'
visualizer = None
warmup_ratio = 0.03
weight_decay = 0
work_dir = '/mnt_llm_A100_V1/shui/LAE/X-SAM/X-SAM/wkdrs/s2_align_pretrain/xsam_phi3_mini_4k_instruct_siglip2_so400m_p14_384_sam_large_e1_gpu16_align_pretrain_skyscript'
