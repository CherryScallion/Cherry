"""
训练监控工具 - 诊断训练问题

记录梯度范数、激活值分布、损失组件等，帮助快速定位问题。
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional
from collections import defaultdict
import matplotlib.pyplot as plt
from pathlib import Path


class TrainingMonitor:
    """
    训练过程监控器
    
    功能:
    1. 记录梯度范数（检测梯度爆炸/消失）
    2. 记录激活值统计（检测激活饱和）
    3. 记录损失组件（分析哪个损失占主导）
    4. 生成可视化报告
    """
    
    def __init__(self, log_dir: str = "logs/monitoring"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics = {
            'grad_norms': [],
            'param_norms': [],
            'loss_components': defaultdict(list),
            'activation_stats': defaultdict(list),
        }
        
        self.hooks = []  # 存储注册的 hooks
    
    def register_model_hooks(self, model: nn.Module, layer_names: Optional[List[str]] = None):
        """
        注册模型 hooks 来捕获激活值
        
        Args:
            model: 要监控的模型
            layer_names: 要监控的层名称列表，None 表示监控所有层
        """
        def make_hook(name):
            def hook(module, input, output):
                if isinstance(output, torch.Tensor):
                    with torch.no_grad():
                        stats = {
                            'mean': float(output.mean().item()),
                            'std': float(output.std().item()),
                            'min': float(output.min().item()),
                            'max': float(output.max().item()),
                            'nan_count': int(torch.isnan(output).sum().item()),
                        }
                        self.metrics['activation_stats'][name].append(stats)
            return hook
        
        # 注册 hooks
        for name, module in model.named_modules():
            if layer_names is None or name in layer_names:
                hook = module.register_forward_hook(make_hook(name))
                self.hooks.append((name, hook))
    
    def log_gradients(self, model: nn.Module, step: int):
        """
        记录梯度范数
        
        Args:
            model: 模型
            step: 当前步数
        """
        total_norm = 0.0
        param_norms = {}
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
                param_norms[name] = float(param_norm.item())
            else:
                param_norms[name] = 0.0
        
        total_norm = total_norm ** (1. / 2)
        
        self.metrics['grad_norms'].append({
            'step': step,
            'total_norm': float(total_norm),
            'param_norms': param_norms
        })
        
        # 检测梯度爆炸/消失
        if total_norm > 100:
            print(f"⚠️  Warning: Large gradient norm detected at step {step}: {total_norm:.2f}")
        elif total_norm < 1e-6:
            print(f"⚠️  Warning: Vanishing gradient detected at step {step}: {total_norm:.2e}")
    
    def log_loss_components(self, loss_dict: Dict[str, float], step: int):
        """
        记录损失组件
        
        Args:
            loss_dict: 损失字典，例如 {'ssim': 0.3, 'mse': 0.2, 'total': 0.5}
            step: 当前步数
        """
        for key, value in loss_dict.items():
            self.metrics['loss_components'][key].append({
                'step': step,
                'value': float(value)
            })
    
    def log_parameter_norms(self, model: nn.Module, step: int):
        """记录参数范数"""
        param_norms = {}
        for name, param in model.named_parameters():
            if param is not None:
                param_norms[name] = float(param.data.norm(2).item())
        
        self.metrics['param_norms'].append({
            'step': step,
            'norms': param_norms
        })
    
    def save_metrics(self, filename: str = "metrics.json"):
        """保存指标到 JSON 文件"""
        filepath = self.log_dir / filename
        
        # 转换 numpy 类型为 Python 原生类型
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                                 np.int16, np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        serializable_metrics = convert_to_serializable(self.metrics)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_metrics, f, indent=2)
        
        print(f"✅ Metrics saved to {filepath}")
    
    def plot_metrics(self, save_path: Optional[str] = None):
        """
        生成可视化报告
        
        Args:
            save_path: 保存路径，None 表示保存到 log_dir
        """
        if save_path is None:
            save_path = self.log_dir / "training_monitor_report.png"
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Monitor Report', fontsize=16)
        
        # 1. 梯度范数
        if self.metrics['grad_norms']:
            steps = [m['step'] for m in self.metrics['grad_norms']]
            norms = [m['total_norm'] for m in self.metrics['grad_norms']]
            axes[0, 0].plot(steps, norms)
            axes[0, 0].set_title('Gradient Norms')
            axes[0, 0].set_xlabel('Step')
            axes[0, 0].set_ylabel('Norm')
            axes[0, 0].grid(True)
            axes[0, 0].axhline(y=100, color='r', linestyle='--', label='Explosion threshold')
            axes[0, 0].axhline(y=1e-6, color='orange', linestyle='--', label='Vanishing threshold')
            axes[0, 0].legend()
        
        # 2. 损失组件
        if self.metrics['loss_components']:
            for key, values in self.metrics['loss_components'].items():
                steps = [v['step'] for v in values]
                vals = [v['value'] for v in values]
                axes[0, 1].plot(steps, vals, label=key)
            axes[0, 1].set_title('Loss Components')
            axes[0, 1].set_xlabel('Step')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # 3. 激活值统计（选择几个关键层）
        if self.metrics['activation_stats']:
            # 选择前 5 个层
            selected_layers = list(self.metrics['activation_stats'].keys())[:5]
            for layer_name in selected_layers:
                stats = self.metrics['activation_stats'][layer_name]
                if stats:
                    means = [s['mean'] for s in stats]
                    steps = list(range(len(means)))
                    axes[1, 0].plot(steps, means, label=layer_name[:30])
            axes[1, 0].set_title('Activation Means (Top 5 Layers)')
            axes[1, 0].set_xlabel('Step')
            axes[1, 0].set_ylabel('Mean Activation')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # 4. 参数范数（选择几个关键参数）
        if self.metrics['param_norms']:
            # 选择几个关键参数
            if self.metrics['param_norms']:
                first_step = self.metrics['param_norms'][0]
                selected_params = list(first_step['norms'].keys())[:5]
                
                for param_name in selected_params:
                    norms = []
                    steps = []
                    for i, step_data in enumerate(self.metrics['param_norms']):
                        if param_name in step_data['norms']:
                            norms.append(step_data['norms'][param_name])
                            steps.append(step_data['step'])
                    if norms:
                        axes[1, 1].plot(steps, norms, label=param_name[:30])
                
                axes[1, 1].set_title('Parameter Norms (Top 5)')
                axes[1, 1].set_xlabel('Step')
                axes[1, 1].set_ylabel('Norm')
                axes[1, 1].legend()
                axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Monitoring report saved to {save_path}")
        plt.close()
    
    def cleanup(self):
        """清理 hooks"""
        for name, hook in self.hooks:
            hook.remove()
        self.hooks.clear()
    
    def __del__(self):
        """析构时清理"""
        self.cleanup()

