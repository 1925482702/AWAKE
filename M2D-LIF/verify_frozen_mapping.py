#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
验证冻结映射的正确性 - 检查新映射是否能正确加载权重
"""

import torch
from pathlib import Path
from ultralytics.nn.tasks import ShiftDetectionModel, DetectionModel

def verify_mapping():
    """验证 teacher->student 映射"""
    
    print("=" * 70)
    print("验证 Teacher -> Student 冻结映射")
    print("=" * 70)
    
    # 实例化 teacher（单分支）和学生（双分支）
    teacher = DetectionModel('ultralytics/cfg/models/v8/yolov8m.yaml', nc=3)
    student = ShiftDetectionModel('./model_yaml/yolov8m_shift_Fusion.yaml', nc=3)
    
    print("\n[Teacher 模型结构]")
    print(f"  总层数: {len(teacher.model)}")
    teacher_params = sum(p.numel() for p in teacher.model.parameters())
    print(f"  总参数数: {teacher_params:,}")
    
    print("\n[Student 模型结构]")
    print(f"  总层数: {len(student.model)}")
    student_params = sum(p.numel() for p in student.model.parameters())
    print(f"  总参数数: {student_params:,}")
    
    # 新的映射表
    teacher_to_rgb = {0:3, 1:5, 2:7, 3:10, 4:12, 5:15, 6:17, 7:20, 8:22}
    teacher_to_ir  = {0:4, 1:6, 2:8, 3:11, 4:13, 5:16, 6:18, 7:21, 8:23}
    frozen_indices = [3,4,5,6,7,8,10,11,12,13,15,16,17,18,20,21,22,23]
    
    print("\n[映射表检查]")
    print(f"  RGB 映射: {teacher_to_rgb}")
    print(f"  IR 映射:  {teacher_to_ir}")
    print(f"  冻结层索引: {frozen_indices}")
    
    # 获取 teacher 和 student 的状态字典
    teacher_state = teacher.model.state_dict()
    student_state = student.model.state_dict()
    
    print(f"\n  Teacher 状态字典键数: {len(teacher_state)}")
    print(f"  Student 状态字典键数: {len(student_state)}")
    
    # 验证映射的可行性
    print("\n[映射可行性检查]")
    missing = []
    shape_mismatch = []
    loaded = 0
    
    for t_idx, s_idx in list(teacher_to_rgb.items()) + list(teacher_to_ir.items()):
        # 从 teacher 找对应层的参数
        t_layer_params = [k for k in teacher_state.keys() if k.startswith(f'model.{t_idx}.')]
        # 从 student 找对应层的参数
        s_layer_params = [k for k in student_state.keys() if k.startswith(f'{s_idx}.')]
        
        if not t_layer_params:
            missing.append(f"  ❌ Teacher L{t_idx}: 无参数")
            continue
        
        for t_key in t_layer_params:
            # 构建对应的 student key
            s_key = t_key.replace(f'model.{t_idx}.', f'{s_idx}.', 1)
            
            if s_key in student_state:
                t_shape = teacher_state[t_key].shape
                s_shape = student_state[s_key].shape
                if t_shape == s_shape:
                    loaded += 1
                else:
                    shape_mismatch.append(f"  ❌ T{t_idx}->S{s_idx} ({t_key}): 形状不匹配 {t_shape} vs {s_shape}")
            else:
                missing.append(f"  ❌ T{t_idx}->S{s_idx}: 未找到学生参数 ({s_key})")
    
    print(f"  ✓ 可成功加载的参数: {loaded}")
    
    if missing:
        print(f"\n  缺失情况:")
        for m in missing[:5]:  # 只显示前5个
            print(m)
        if len(missing) > 5:
            print(f"  ... 还有 {len(missing) - 5} 个缺失")
    
    if shape_mismatch:
        print(f"\n  形状不匹配:")
        for s in shape_mismatch[:5]:
            print(s)
        if len(shape_mismatch) > 5:
            print(f"  ... 还有 {len(shape_mismatch) - 5} 个不匹配")
    
    # 计算冻结参数数
    print("\n[冻结参数统计]")
    frozen_param_count = 0
    for name, param in student.named_parameters():
        parts = name.split('.')
        if len(parts) >= 2:
            try:
                layer_idx = int(parts[1]) if parts[0] == 'model' else int(parts[0])
                if layer_idx in frozen_indices:
                    frozen_param_count += param.numel()
            except ValueError:
                pass
    
    print(f"  应冻结的层索引: {sorted(set(teacher_to_rgb.values()) | set(teacher_to_ir.values()))}")
    print(f"  双分支 backbone 层总参数: ~{frozen_param_count:,}")
    
    # 与旧映射对比
    print("\n[与旧映射的对比]")
    old_teacher_to_rgb = {0:3, 1:5, 2:7, 3:9, 4:11, 5:14, 6:16, 7:19, 8:21}
    old_teacher_to_ir = {0:4, 1:6, 2:8, 3:10, 4:12, 5:15, 6:17, 7:20, 8:22}
    old_frozen = list(set(old_teacher_to_rgb.values()) | set(old_teacher_to_ir.values()))
    
    print(f"  旧映射 RGB: {old_teacher_to_rgb}")
    print(f"  旧映射 IR:  {old_teacher_to_ir}")
    print(f"  旧冻结层 ({len(old_frozen)}): {sorted(old_frozen)}")
    
    old_frozen_param = 0
    for name, param in student.named_parameters():
        parts = name.split('.')
        if len(parts) >= 2:
            try:
                layer_idx = int(parts[1]) if parts[0] == 'model' else int(parts[0])
                if layer_idx in old_frozen:
                    old_frozen_param += param.numel()
            except ValueError:
                pass
    print(f"  旧映射下冻结参数: ~{old_frozen_param:,}")
    
    print("\n" + "=" * 70)
    print("总结:")
    print(f"  新映射冻结参数: ~{frozen_param_count:,}")
    print(f"  旧映射冻结参数: ~{old_frozen_param:,}")
    print(f"  改进: {'✓ 正确修复' if frozen_param_count > old_frozen_param else '❌ 未改进'}")
    print("=" * 70)

if __name__ == '__main__':
    verify_mapping()
