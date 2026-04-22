#!/usr/bin/env python
"""Validate a dual-modal detection model with Ultralytics metrics."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.engine.validator import callbacks
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.tasks import attempt_load_one_weight
from ultralytics.utils import LOGGER
from ultralytics.utils.checks import check_imgsz
from ultralytics.utils.ops import Profile
from ultralytics.utils.torch_utils import de_parallel, smart_inference_mode
from ultralytics.utils import TQDM, colorstr


def parse_args():
    parser = argparse.ArgumentParser(description='Validate a dual-modal detection model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model weights (.pt)')
    parser.add_argument('--data', type=str, required=True, help='Dataset yaml path')
    parser.add_argument('--imgsz', type=int, default=640, help='Validation image size')
    parser.add_argument('--batch', type=int, default=8, help='Training batch size reference. Validation uses 2x by default to match trainer behavior.')
    parser.add_argument('--val-batch', type=int, default=None, help='Explicit validation batch size. Defaults to 2x --batch for detect task.')
    parser.add_argument('--device', type=str, default='0', help='CUDA device id or cpu')
    parser.add_argument('--workers', type=int, default=8, help='Dataloader workers')
    parser.add_argument('--conf', type=float, default=0.001, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.7, help='NMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=300, help='Maximum detections per image')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'test'], help='Dataset split')
    parser.add_argument('--project', type=str, default='./runs/val_multimodal', help='Output project directory')
    parser.add_argument('--name', type=str, default='exp', help='Run name')
    parser.add_argument('--save-json', action='store_true', help='Save COCO-style json when supported')
    parser.add_argument('--save-txt', action='store_true', help='Save txt predictions')
    parser.add_argument('--plots', action='store_true', help='Save validation plots')
    parser.add_argument('--half', action='store_true', help='Use FP16 during validation')
    return parser.parse_args()


class RawModelDetectionValidator(DetectionValidator):
    """Use official DetectionValidator logic on an already-loaded PyTorch model."""

    @smart_inference_mode()
    def __call__(self, trainer=None, model=None):
        if trainer is not None:
            return super().__call__(trainer=trainer)
        if model is None:
            raise ValueError('RawModelDetectionValidator requires a loaded model instance.')

        self.training = False
        callbacks.add_integration_callbacks(self)
        self.device = next(model.parameters()).device
        self.args.half = bool(self.args.half and self.device.type != 'cpu')
        self.data = self.data or check_det_dataset(self.args.data)
        self.stride = max(int(model.stride.max() if hasattr(model, 'stride') else 32), 32)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=self.stride, max_dim=1)
        if self.device.type in ('cpu', 'mps'):
            self.args.workers = 0

        self.dataloader = self.dataloader or self.get_dataloader(self.data.get(self.args.split), self.args.batch)
        model = model.half() if self.args.half else model.float()
        model.eval()

        dt = Profile(), Profile(), Profile(), Profile()
        bar = TQDM(self.dataloader, desc=self.get_desc(), total=len(self.dataloader))
        self.init_metrics(de_parallel(model))
        self.jdict = []

        for batch_i, batch in enumerate(bar):
            self.run_callbacks('on_val_batch_start')
            self.batch_i = batch_i

            with dt[0]:
                batch = self.preprocess(batch)

            with dt[1]:
                preds = model(batch['img'])

            with dt[2]:
                preds = self.postprocess(preds)

            self.update_metrics(preds, batch)

            if self.args.plots and batch_i < 3:
                self.plot_val_samples(batch, batch_i)
                self.plot_predictions(batch, preds, batch_i)

            self.run_callbacks('on_val_batch_end')

        stats = self.get_stats()
        self.check_stats(stats)
        self.speed = dict(zip(self.speed.keys(), (x.t / len(self.dataloader.dataset) * 1e3 for x in dt)))
        self.finalize_metrics()
        self.print_results()
        self.run_callbacks('on_val_end')

        LOGGER.info('Speed: %.1fms preprocess, %.1fms inference, %.1fms loss, %.1fms postprocess per image' %
                    tuple(self.speed.values()))
        if self.args.save_json and self.jdict:
            with open(str(self.save_dir / 'predictions.json'), 'w') as file:
                LOGGER.info(f'Saving {file.name}...')
                json.dump(self.jdict, file)
            stats = self.eval_json(stats)
        if self.args.plots or self.args.save_json:
            LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}")
        return stats


def build_per_class_rows(metrics):
    names = metrics.names if isinstance(metrics.names, dict) else {i: name for i, name in enumerate(metrics.names)}
    nc = len(names)
    precision = [0.0] * nc
    recall = [0.0] * nc
    map50 = [0.0] * nc
    map50_95 = [0.0] * nc
    has_ap = [False] * nc

    for metric_idx, class_idx in enumerate(metrics.ap_class_index):
        class_idx = int(class_idx)
        precision[class_idx] = float(metrics.box.p[metric_idx])
        recall[class_idx] = float(metrics.box.r[metric_idx])
        map50[class_idx] = float(metrics.box.ap50[metric_idx])
        map50_95[class_idx] = float(metrics.box.ap[metric_idx])
        has_ap[class_idx] = True

    rows = []
    for class_idx in range(nc):
        rows.append({
            'class_id': class_idx,
            'class_name': names[class_idx],
            'precision': precision[class_idx],
            'recall': recall[class_idx],
            'map50': map50[class_idx],
            'map50_95': map50_95[class_idx],
            'has_ground_truth': has_ap[class_idx],
        })
    return rows


def print_summary(metrics, per_class_rows):
    mean_precision, mean_recall, mean_map50, mean_map50_95 = metrics.box.mean_results()
    LOGGER.info('')
    LOGGER.info('=' * 72)
    LOGGER.info('Overall Metrics')
    LOGGER.info('=' * 72)
    LOGGER.info(f'Precision:  {mean_precision:.6f}')
    LOGGER.info(f'Recall:     {mean_recall:.6f}')
    LOGGER.info(f'mAP50:      {mean_map50:.6f}')
    LOGGER.info(f'mAP50-95:   {mean_map50_95:.6f}')

    LOGGER.info('')
    LOGGER.info('=' * 72)
    LOGGER.info('Per-Class Metrics')
    LOGGER.info('=' * 72)
    header = f"{'class_id':>8} {'class_name':>20} {'P':>10} {'R':>10} {'mAP50':>10} {'mAP50-95':>12}"
    LOGGER.info(header)
    for row in per_class_rows:
        LOGGER.info(
            f"{row['class_id']:>8} {row['class_name']:>20} "
            f"{row['precision']:>10.6f} {row['recall']:>10.6f} {row['map50']:>10.6f} {row['map50_95']:>12.6f}"
        )


def save_reports(metrics, per_class_rows):
    save_dir = Path(metrics.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    mean_precision, mean_recall, mean_map50, mean_map50_95 = metrics.box.mean_results()
    summary = {
        'model_metrics': {
            'precision': float(mean_precision),
            'recall': float(mean_recall),
            'map50': float(mean_map50),
            'map50_95': float(mean_map50_95),
        },
        'per_class_metrics': per_class_rows,
    }

    json_path = save_dir / 'metrics_summary.json'
    csv_path = save_dir / 'per_class_metrics.csv'

    with json_path.open('w', encoding='utf-8') as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    with csv_path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(
            file,
            fieldnames=['class_id', 'class_name', 'precision', 'recall', 'map50', 'map50_95', 'has_ground_truth'],
        )
        writer.writeheader()
        writer.writerows(per_class_rows)

    LOGGER.info('')
    LOGGER.info(f'Saved metrics json: {json_path}')
    LOGGER.info(f'Saved per-class csv: {csv_path}')


def resolve_device(device_arg):
    return f'cuda:{device_arg}' if str(device_arg).isdigit() else str(device_arg)


def load_checkpoint_payload(model_path):
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    if isinstance(checkpoint, dict):
        model = checkpoint.get('ema') or checkpoint.get('model') or checkpoint
    else:
        model = checkpoint

    return checkpoint, model


def checkpoint_has_shift_head(model_path):
    _, model = load_checkpoint_payload(model_path)
    if not hasattr(model, 'modules'):
        return False
    return any(type(module).__name__ == 'ShiftHead' for module in model.modules())


def load_model(model_path, device):
    _, model = load_checkpoint_payload(model_path)

    if not hasattr(model, 'eval'):
        raise TypeError('Checkpoint does not contain a runnable model object. Please provide a .pt with model/ema.')

    patch_shift_head_compatibility(model)
    model = model.to(device)
    patch_detect_runtime_tensors(model, device)
    model.eval()
    return model


def patch_shift_head_compatibility(model):
    for module in model.modules():
        if type(module).__name__ != 'ShiftHead':
            continue

        if not hasattr(module, 'ch_rgb'):
            module.ch_rgb = infer_shift_channels(module, 'rgb')
        if not hasattr(module, 'ch_ir'):
            module.ch_ir = infer_shift_channels(module, 'ir')


def patch_detect_runtime_tensors(model, device):
    target_device = torch.device(device)
    tensor_attrs = ('stride', 'strides', 'anchors')

    for module in model.modules():
        for attr_name in tensor_attrs:
            attr_value = getattr(module, attr_name, None)
            if isinstance(attr_value, torch.Tensor):
                setattr(module, attr_name, attr_value.to(target_device))


def infer_shift_channels(shift_head, modality):
    prefix = 'shift_p'
    inferred = []
    for level in ('3', '4', '5'):
        submodule = getattr(shift_head, f'{prefix}{level}', None)
        channels = extract_cross_modal_channels(submodule)
        inferred.append(channels)

    if any(channel is None for channel in inferred):
        return (256, 512, 1024)
    return tuple(inferred)


def extract_cross_modal_channels(module):
    if module is None:
        return None

    if hasattr(module, 'query_proj') and hasattr(module.query_proj, 'in_channels'):
        return int(module.query_proj.in_channels)

    if hasattr(module, 'conv') and len(module.conv) > 0 and hasattr(module.conv[0], 'in_channels'):
        return int(module.conv[0].in_channels // 2)

    return None


def load_data_cfg(data_path):
    checked = check_det_dataset(data_path)
    with open(data_path, 'r', encoding='utf-8') as file:
        raw_cfg = yaml.safe_load(file)

    names = checked.get('names') or raw_cfg.get('names') or {}
    checked['names'] = names
    return checked


def get_effective_val_batch(args):
    return args.val_batch if args.val_batch is not None else args.batch * 2


def build_replay_overrides(args):
    checkpoint, _ = load_checkpoint_payload(args.model)
    train_args = dict(checkpoint.get('train_args') or {})
    train_args.update({
        'model': args.model,
        'data': args.data,
        'device': args.device,
        'imgsz': args.imgsz,
        'batch': args.batch,
        'workers': args.workers,
        'project': args.project,
        'name': args.name,
        'conf': args.conf,
        'iou': args.iou,
        'max_det': args.max_det,
        'save_json': args.save_json,
        'save_txt': args.save_txt,
        'plots': args.plots,
        'half': args.half,
        'split': args.split,
        'task': 'detect',
        'mode': 'train',
    })
    return train_args


def run_trainer_replay_validation(args):
    overrides = build_replay_overrides(args)
    trainer = DetectionTrainer(overrides=overrides)
    trainer.save_dir = Path(args.project) / args.name
    trainer.wdir = trainer.save_dir / 'weights'
    trainer.last = trainer.wdir / 'last.pt'
    trainer.best = trainer.wdir / 'best.pt'
    trainer.save_dir.mkdir(parents=True, exist_ok=True)

    loaded_model, _ = attempt_load_one_weight(args.model, device='cpu', fuse=False)
    trainer.model = loaded_model.float()

    val_batch = get_effective_val_batch(args)
    trainer.test_loader = trainer.get_dataloader(trainer.testset, batch_size=val_batch, rank=-1, mode='val')
    trainer.validator = trainer.get_validator()
    trainer.validator.args.plots = args.plots
    stats = trainer.validator(model=args.model)
    if isinstance(stats, dict):
        stats.pop('fitness', None)
    return trainer.validator.metrics


def run_validation(model, args, save_dir, data_cfg):
    val_batch = get_effective_val_batch(args)
    validator_args = get_cfg(overrides={
        'data': args.data,
        'imgsz': args.imgsz,
        'batch': val_batch,
        'device': args.device,
        'workers': args.workers,
        'conf': args.conf,
        'iou': args.iou,
        'max_det': args.max_det,
        'half': args.half,
        'save_json': args.save_json,
        'save_txt': args.save_txt,
        'save_hybrid': False,
        'single_cls': False,
        'rect': True,
        'plots': args.plots,
        'verbose': True,
        'split': args.split,
        'task': 'detect',
        'mode': 'val',
    })

    validator = RawModelDetectionValidator(dataloader=None, save_dir=save_dir, args=validator_args)
    validator.data = data_cfg
    validator(model=model)
    return validator.metrics


def main():
    args = parse_args()
    save_dir = Path(args.project) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    LOGGER.info(f'Loading model from: {args.model}')
    LOGGER.info(f'Validation device: {device}')
    LOGGER.info(f'Validation batch size: {get_effective_val_batch(args)}')

    if not checkpoint_has_shift_head(args.model):
        LOGGER.info('Detected standard detection checkpoint, replaying trainer final_eval validation path.')
        metrics = run_trainer_replay_validation(args)
        per_class_rows = build_per_class_rows(metrics)
        print_summary(metrics, per_class_rows)
        save_reports(metrics, per_class_rows)
        return

    model = load_model(args.model, device)
    data_cfg = load_data_cfg(args.data)
    metrics = run_validation(model, args, save_dir, data_cfg)

    per_class_rows = build_per_class_rows(metrics)
    print_summary(metrics, per_class_rows)
    save_reports(metrics, per_class_rows)


if __name__ == '__main__':
    main()