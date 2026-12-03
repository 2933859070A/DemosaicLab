# Stage 1: pixel-loss fine-tuning of BasicVSR++.
# Run through `python -m lab.cli train` so that paths/profiles are filled in.

experiment_name = 'mixed_stage1'
work_dir = './experiments/basicvsrpp/mixed_stage1'
save_dir = './experiments/basicvsrpp'

model = dict(
    type='BasicVSR',
    generator=dict(
        type='BasicVSRPlusPlusNet',
        mid_channels=64,
        num_blocks=15,
        spynet_pretrained='models/pretrained/spynet_20210409-c6c1bd09.pth'),
    pixel_loss=dict(type='CharbonnierLoss', loss_weight=1.0, reduction='mean'),
    train_cfg=dict(fix_iter=1000000),
    data_preprocessor=dict(
        type='DataPreprocessor',
        mean=[0., 0., 0.],
        std=[255., 255., 255.],
    ))

data_root = 'datasets/clips'

train_dataloader = dict(
    num_workers=2,
    batch_size=1,
    persistent_workers=False,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='MosaicClipDataset',
        clip_root=data_root + '/train',
        profile='mixed',
        num_frame=8,
        lq_size=256,
        crop_size=384,
        deterministic=False),
    collate_fn=dict(type='default_collate'))

val_dataloader = dict(
    num_workers=1,
    batch_size=1,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='MosaicClipDataset',
        clip_root=data_root + '/val',
        profile='mixed',
        num_frame=8,
        lq_size=256,
        crop_size=384,
        deterministic=True),
    collate_fn=dict(type='default_collate'))

val_evaluator = dict(
    type='Evaluator', metrics=[
        dict(type='PSNR'),
        dict(type='SSIM'),
    ])

train_cfg = dict(type='IterBasedTrainLoop', max_iters=5000, val_interval=500)
val_cfg = dict(type='MultiValLoop')

optim_wrapper = dict(
    constructor='DefaultOptimWrapperConstructor',
    type='OptimWrapper',
    optimizer=dict(type='Adam', lr=2e-5, betas=(0.9, 0.99)),
    paramwise_cfg=dict(custom_keys={'spynet': dict(lr_mult=0.25)}))

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='spawn', opencv_num_threads=2),
    dist_cfg=dict(backend='gloo'))

vis_backends = [dict(type='TensorboardVisBackend')]
visualizer = dict(
    name='visualizer',
    type='ConcatImageVisualizer',
    vis_backends=vis_backends,
    fn_key='gt_path',
    img_keys=['gt_img', 'input', 'pred_img'],
    bgr2rgb=True)
custom_hooks = [dict(type='BasicVisualizationHook', interval=200)]

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=500,
                    out_dir=work_dir, max_keep_ckpts=20),
    logger=dict(type='LoggerHook', interval=20, log_metric_by_epoch=False))

load_from = 'models/pretrained/lada_mosaic_restoration_model_generic_v1.2.pth'
resume = False
