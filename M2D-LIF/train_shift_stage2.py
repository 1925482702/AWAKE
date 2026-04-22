#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage-2 训练脚本：保留 shift 分支结构，但冻结 backbone/FusionAdd/ShiftHead，仅训练 neck 和 detect head。"""

import argparse
import os
import sys
from copy import copy
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from ultralytics.models import yolo
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import ShiftDetectionModel, attempt_load_one_weight
from ultralytics.utils import LOGGER, RANK
from ultralytics.utils.shift_params import shift_param_manager
from ultralytics.utils.torch_utils import intersect_dicts


class Stage2FusionTrainer(DetectionTrainer):
    """二阶段训练器：保留 shift 结构，冻结 backbone/FusionAdd/ShiftHead，只训练 Neck 和 Detect Head。"""

    def __init__(self, stage1_weights=None, **kwargs):
        self.stage1_weights = stage1_weights
        # yolov8m_shift_Fusion.yaml:
        # 0-25 为 backbone（含 FusionAdd 与 SPPF），39 为 ShiftHead。
        # 仅保留 26-38 的 neck + Detect Head 可训练。
        self._frozen_layer_indices = list(range(26)) + [39]
        self.loss_names = ('box_loss', 'cls_loss', 'dfl_loss', 'shift_loss')
        super().__init__(**kwargs)
        self._mask_schedule_state = None
        self.add_callback('on_train_epoch_start', self._on_train_epoch_start)

    def set_model_attributes(self):
        super().set_model_attributes()
        self.model.args.shift_weight = 0.0

    def get_validator(self):
        self.loss_names = ('box_loss', 'cls_loss', 'dfl_loss', 'shift_loss')
        validator = yolo.detect.DetectionValidator(self.test_loader,
                                                   save_dir=self.save_dir,
                                                   args=copy(self.args),
                                                   _callbacks=self.callbacks)
        validator.loss_names = list(self.loss_names)
        return validator

    def label_loss_items(self, loss_items=None, prefix='train'):
        keys = [f'{prefix}/{x}' for x in self.loss_names]
        if loss_items is not None:
            loss_items = [round(float(x), 5) for x in loss_items]
            return dict(zip(keys, loss_items))
        return keys

    def _setup_train(self, world_size):
        super()._setup_train(world_size)
        self._enforce_shift_zero_weight()
        trainable_params = [param for param in self.model.parameters() if param.requires_grad]
        trainable_count = sum(param.numel() for param in trainable_params)
        frozen_count = sum(param.numel() for param in self.model.parameters() if not param.requires_grad)
        total_count = trainable_count + frozen_count
        LOGGER.info(
            f'Stage-2 参数统计 | 冻结参数: {frozen_count:,} | 可训练参数: {trainable_count:,} | 总参数: {total_count:,}'
        )

        if trainable_params:
            self.optimizer = self._rebuild_optimizer_with_trainable_params()

        if hasattr(self, 'scheduler') and self.scheduler is not None:
            last_epoch = self.scheduler.last_epoch if hasattr(self.scheduler, 'last_epoch') else self.epoch - 1
            lr_lambda = self.scheduler.lr_lambdas if hasattr(self.scheduler, 'lr_lambdas') else None
            if hasattr(self.scheduler, 'lr_lambdas') and lr_lambda is not None:
                self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda, last_epoch=last_epoch)

    def _rebuild_optimizer_with_trainable_params(self):
        filtered_param_groups = []
        for group in self.optimizer.param_groups:
            trainable_group_params = [param for param in group['params'] if param.requires_grad]
            if not trainable_group_params:
                continue

            new_group = {key: value for key, value in group.items() if key != 'params'}
            new_group['params'] = trainable_group_params
            filtered_param_groups.append(new_group)

        if not filtered_param_groups:
            raise RuntimeError('Stage-2 没有可训练参数，无法重建 optimizer。')

        LOGGER.info(f'Stage-2 optimizer param groups: {len(filtered_param_groups)}')
        return self.optimizer.__class__(filtered_param_groups, **self.optimizer.defaults)

    def _on_train_epoch_start(self, trainer):
        self._enforce_shift_zero_weight()
        if not getattr(self.args, 'stage2_enable_mask', False) and not getattr(self.args, 'stage2_use_mask_schedule', False):
            return
        self._apply_mask_schedule_for_epoch(self.epoch)

    def _enforce_shift_zero_weight(self):
        """强制 stage-2 的 shift loss 权重为 0，避免继承一阶段共享内存中的旧值。"""
        self.args.shift_weight = 0.0
        if hasattr(self, 'model') and self.model is not None and hasattr(self.model, 'args'):
            self.model.args.shift_weight = 0.0
        shift_param_manager.update_params(weight=0.0)

    def _apply_mask_schedule_for_epoch(self, epoch):
        mask_enabled, mask_prob, stage_name = self._resolve_mask_schedule(epoch)
        schedule_state = (mask_enabled, mask_prob, stage_name)
        if schedule_state == self._mask_schedule_state:
            return

        self.args.stage2_enable_mask = mask_enabled
        self.args.stage2_mask_prob = mask_prob
        self._mask_schedule_state = schedule_state

        if hasattr(self, 'train_loader') and self.train_loader is not None:
            self.train_loader.dataset.transforms = self.train_loader.dataset.build_transforms(hyp=self.args)
            self.train_loader.reset()

        LOGGER.info(
            f'Stage-2 mask schedule | epoch={epoch + 1:02d}/{self.args.epochs} | stage={stage_name} | '
            f'enabled={mask_enabled} | prob={mask_prob:.2f}'
        )

    def _resolve_mask_schedule(self, epoch):
        total_epochs = max(int(getattr(self.args, 'epochs', 0)), 1)
        stage_probs = (0.10, 0.30, 0.50, 0.70, 0.90)
        stage_idx = min((epoch * 5) // total_epochs, 4)
        mask_prob = stage_probs[stage_idx]
        return True, mask_prob, f'mask_{mask_prob:.2f}'

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = ShiftDetectionModel(cfg, nc=self.data['nc'], verbose=verbose and RANK == -1)
        load_weights = self.stage1_weights or weights
        if load_weights:
            pretrained_model, _ = attempt_load_one_weight(load_weights, device='cpu', fuse=False)
            self._load_stage1_weights(model, pretrained_model, verbose=verbose)
            LOGGER.info(f'Stage-2 已加载预训练权重: {load_weights}')

        existing_freeze = []
        if hasattr(self.args, 'freeze'):
            if isinstance(self.args.freeze, list):
                existing_freeze = self.args.freeze
            elif isinstance(self.args.freeze, int):
                existing_freeze = list(range(self.args.freeze))

        self.args.freeze = sorted(set(existing_freeze + list(self._frozen_layer_indices)))
        for name, param in model.named_parameters():
            layer_idx = self._extract_layer_index(name)
            if layer_idx in self._frozen_layer_indices:
                param.requires_grad = False

        LOGGER.info(f'Stage-2 冻结层索引: {self.args.freeze}')
        return model

    def _load_stage1_weights(self, model, pretrained_model, verbose=True):
        source_state = pretrained_model.float().state_dict()
        target_state = model.state_dict()
        remapped_source_state, remapped_count = self._remap_shift_state_dict(source_state)
        matched_state = intersect_dicts(remapped_source_state, target_state)
        model.load_state_dict(matched_state, strict=False)

        if verbose:
            LOGGER.info(
                f'Stage-2 权重迁移: {len(matched_state)}/{len(target_state)} 项 '
                f'(其中层号重映射 {remapped_count} 项)'
            )

    def _remap_shift_state_dict(self, source_state):
        index_map = self._build_shift_to_stage2_index_map()
        remapped_state = {}
        remapped_count = 0

        for key, value in source_state.items():
            new_key = self._remap_state_key(key, index_map)
            if new_key is None:
                continue
            if new_key != key:
                remapped_count += 1
            remapped_state[new_key] = value

        return remapped_state, remapped_count

    @staticmethod
    def _build_shift_to_stage2_index_map():
        # Stage-2 直接沿用与 stage-1 相同的 yolov8m_shift_Fusion.yaml，层号保持一致。
        return {idx: idx for idx in range(40)}

    @staticmethod
    def _remap_state_key(key, index_map):
        parts = key.split('.')
        if len(parts) < 2 or parts[0] != 'model':
            return key

        try:
            layer_idx = int(parts[1])
        except ValueError:
            return key

        if layer_idx not in index_map:
            return None

        parts[1] = str(index_map[layer_idx])
        return '.'.join(parts)

    @staticmethod
    def _extract_layer_index(name):
        parts = name.split('.')
        if len(parts) < 2:
            return None
        try:
            return int(parts[1]) if parts[0] == 'model' else int(parts[0])
        except ValueError:
            return None

def parse_args():
    parser = argparse.ArgumentParser(description='Stage-2 fine-tuning with frozen backbone/FusionAdd/ShiftHead')
    parser.add_argument('--weights', type=str, required=True, help='Stage-1 最佳权重路径')
    parser.add_argument('--data', type=str, required=True, help='数据集配置文件')
    parser.add_argument('--model', type=str, default='./model_yaml/yolov8m_shift_Fusion.yaml', help='与一阶段保持一致的 Shift Fusion 模型配置文件')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--project', type=str, default='./runs/stage2_fusionadd')
    parser.add_argument('--name', type=str, default='train')
    parser.add_argument('--enable_mask', action='store_true', help='开启二阶段非重叠目标遮挡增强')
    parser.add_argument('--stage2_mask_prob', type=float, default=None)
    parser.add_argument('--stage2_mask_ratio', type=float, default=None)
    parser.add_argument('--stage2_mask_padding', type=float, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if not os.path.exists(args.model):
        raise FileNotFoundError(f'Model config not found: {args.model}')
    if not os.path.exists(args.weights):
        raise FileNotFoundError(f'Stage-1 weights not found: {args.weights}')

    LOGGER.info('=' * 60)
    LOGGER.info('Stage-2 保留 Shift 结构的二阶段训练')
    LOGGER.info('=' * 60)
    LOGGER.info(f'Stage-1 权重: {args.weights}')
    LOGGER.info(f'模型配置: {args.model}')
    LOGGER.info(f'数据集: {args.data}')
    LOGGER.info(f'训练参数: epochs={args.epochs}, batch={args.batch}, lr={args.lr}')
    LOGGER.info('Stage-2 策略: 冻结 backbone/FusionAdd/ShiftHead，shift_weight=0，仅训练 neck + Detect Head')
    LOGGER.info(f'开启 mask 增强: {args.enable_mask}')
    if args.enable_mask:
        if args.stage2_mask_ratio is None or args.stage2_mask_padding is None:
            raise ValueError('开启 --enable_mask 时，必须同时提供 --stage2_mask_ratio、--stage2_mask_padding')
        LOGGER.info(
            'Stage-2 mask schedule: total_epochs 按 5 个阶段等分，概率依次为 '
            '0.10 / 0.30 / 0.50 / 0.70 / 0.90'
        )
        LOGGER.info(f'Stage-2 mask params: mask_ratio={args.stage2_mask_ratio}, padding={args.stage2_mask_padding}')

    train_args = {
        'model': args.model,
        'data': args.data,
        'epochs': args.epochs,
        'imgsz': args.imgsz,
        'device': f'cuda:{args.device}' if args.device >= 0 else 'cpu',
        'batch': args.batch,
        'workers': args.workers,
        'project': args.project,
        'name': args.name,
        'lr0': args.lr,
        'patience': 20,
        'save_period': 5,
        'close_mosaic': 0,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        'optimizer': 'SGD',
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'shift_weight': 0.0,
        'stage2_mode': True,
        'stage2_enable_mask': args.enable_mask,
        'stage2_use_mask_schedule': args.enable_mask,
    }

    if args.enable_mask:
        train_args.update({
            'stage2_mask_prob': 0.3,
            'stage2_mask_ratio': args.stage2_mask_ratio,
            'stage2_mask_padding': args.stage2_mask_padding,
        })

    trainer = Stage2FusionTrainer(overrides=train_args, stage1_weights=args.weights)
    trainer.train()
    LOGGER.info(f'✓ Stage-2 训练完成，结果保存在: {trainer.save_dir}')


if __name__ == '__main__':
    main()