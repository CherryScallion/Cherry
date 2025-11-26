"""
组件消融实验框架

系统测试每个组件的贡献，找出哪些组件有效，哪些是负担。
"""

import os
import json
import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from pathlib import Path
import yaml

from ..models.main_model import CherryFusionNet
from ..training.trainer import train_one_epoch, validate
from ..training.loss import BalancedSSIM_MSELoss
import torch.optim as optim


class AblationConfig:
    """消融实验配置"""
    
    def __init__(self, name: str, **kwargs):
        self.name = name
        self.config = kwargs
    
    def to_dict(self):
        return {'name': self.name, **self.config}


class AblationExperiment:
    """
    消融实验管理器
    
    系统测试不同配置组合，找出最优架构。
    """
    
    def __init__(self, base_config_path: str = "configs/config.yaml"):
        self.base_config_path = base_config_path
        self.results = {}
        
        # 定义消融实验配置
        self.ablation_configs = [
            AblationConfig(
                name="baseline_freq_only",
                use_branches=False,
                use_attention=False,
                use_injection=False,
                description="只用 freq_map -> UNet（最简单）"
            ),
            AblationConfig(
                name="+branches",
                use_branches=True,
                use_attention=False,
                use_injection=False,
                description="加入多分支，但不用注意力融合"
            ),
            AblationConfig(
                name="+attention",
                use_branches=True,
                use_attention=True,
                use_injection=False,
                description="加入注意力融合，但不用瓶颈注入"
            ),
            AblationConfig(
                name="+injection",
                use_branches=True,
                use_attention=True,
                use_injection=True,
                description="完整模型（所有组件）"
            ),
            AblationConfig(
                name="branches_only_no_unet",
                use_branches=True,
                use_attention=True,
                use_injection=False,
                use_unet=False,
                description="只用分支+注意力，不用 UNet"
            ),
        ]
    
    def create_model(self, config: AblationConfig, base_config: dict) -> nn.Module:
        """
        根据消融配置创建模型
        
        注意: 这需要修改 main_model.py 支持这些开关
        """
        # 这里需要修改 CherryFusionNet 支持这些参数
        # 暂时返回标准模型，实际使用时需要修改架构
        
        model_config = base_config.get('model', {})
        
        model = CherryFusionNet(
            c_channels=model_config.get('eeg_channels', 64),
            hidden_dim=model_config.get('hidden_dim', 64),
            fmri_channels=model_config.get('fmri_channels', 30),
            config=base_config
        )
        
        return model
    
    def run_single_experiment(
        self,
        config: AblationConfig,
        train_loader,
        val_loader,
        device: torch.device,
        epochs: int = 5,  # 消融实验用较少 epoch
        base_config: dict = None
    ) -> Dict:
        """
        运行单个消融实验
        
        Returns:
            包含训练结果的字典
        """
        print(f"\n{'='*60}")
        print(f"Running ablation: {config.name}")
        print(f"Description: {config.description}")
        print(f"{'='*60}\n")
        
        # 创建模型
        model = self.create_model(config, base_config or {})
        model.to(device)
        
        # 创建优化器和损失函数
        criterion = BalancedSSIM_MSELoss(lambda1=0.5, lambda2=0.5, data_range=1.0)
        optimizer = optim.AdamW(model.parameters(), lr=1e-4)
        
        # 训练
        train_losses = []
        val_losses = []
        
        for epoch in range(1, epochs + 1):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )
            val_loss = validate(model, val_loader, criterion, device, epoch)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            print(f"Epoch {epoch}/{epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f}")
        
        # 计算最终指标
        model.eval()
        total_ssim = 0.0
        total_mse = 0.0
        count = 0
        
        with torch.no_grad():
            for batch in val_loader:
                time_x = batch['time_x'].to(device)
                chan_x = batch['chan_x'].to(device)
                freq_x = batch['freq_x'].to(device)
                freq_map = batch['freq_map'].to(device)
                fmri_y = batch['fmri_y'].to(device)
                
                if fmri_y.ndim == 3:
                    fmri_y = fmri_y.unsqueeze(0)
                
                pred = model(time_x, chan_x, freq_x, freq_map)
                
                from ..training.loss import _ssim_2d
                import torch.nn.functional as F
                
                ssim_val = _ssim_2d(pred, fmri_y, window_size=11, sigma=1.5, data_range=1.0, size_average=True)
                mse_val = F.mse_loss(pred, fmri_y)
                
                bs = pred.size(0)
                total_ssim += ssim_val.item() * bs
                total_mse += mse_val.item() * bs
                count += bs
        
        avg_ssim = total_ssim / max(count, 1)
        avg_mse = total_mse / max(count, 1)
        
        result = {
            'config': config.to_dict(),
            'train_losses': train_losses,
            'val_losses': val_losses,
            'final_train_loss': train_losses[-1],
            'final_val_loss': val_losses[-1],
            'final_ssim': avg_ssim,
            'final_mse': avg_mse,
        }
        
        return result
    
    def run_all(
        self,
        train_loader,
        val_loader,
        device: torch.device,
        epochs_per_experiment: int = 5,
        base_config: dict = None
    ) -> Dict:
        """
        运行所有消融实验
        
        Returns:
            包含所有实验结果的字典
        """
        all_results = {}
        
        for config in self.ablation_configs:
            try:
                result = self.run_single_experiment(
                    config, train_loader, val_loader, device, epochs_per_experiment, base_config
                )
                all_results[config.name] = result
            except Exception as e:
                print(f"❌ Experiment {config.name} failed: {e}")
                all_results[config.name] = {'error': str(e)}
        
        return all_results
    
    def save_results(self, results: Dict, output_path: str = "ablation_results.json"):
        """保存实验结果"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Results saved to {output_path}")
    
    def generate_report(self, results: Dict, output_path: str = "ablation_report.md"):
        """生成 Markdown 报告"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        lines = [
            "# Ablation Study Report",
            "",
            "## Summary",
            "",
            "| Configuration | Final Val Loss | Final SSIM | Final MSE | Description |",
            "|--------------|----------------|------------|-----------|-------------|"
        ]
        
        # 按验证损失排序
        sorted_results = sorted(
            [(k, v) for k, v in results.items() if 'error' not in v],
            key=lambda x: x[1].get('final_val_loss', float('inf'))
        )
        
        for name, result in sorted_results:
            config = result.get('config', {})
            lines.append(
                f"| {name} | "
                f"{result.get('final_val_loss', 'N/A'):.4f} | "
                f"{result.get('final_ssim', 'N/A'):.4f} | "
                f"{result.get('final_mse', 'N/A'):.6f} | "
                f"{config.get('description', 'N/A')} |"
            )
        
        lines.extend([
            "",
            "## Detailed Results",
            ""
        ])
        
        for name, result in results.items():
            lines.append(f"### {name}")
            lines.append("")
            if 'error' in result:
                lines.append(f"**Error**: {result['error']}")
            else:
                lines.append(f"- Final Validation Loss: {result.get('final_val_loss', 'N/A'):.6f}")
                lines.append(f"- Final SSIM: {result.get('final_ssim', 'N/A'):.4f}")
                lines.append(f"- Final MSE: {result.get('final_mse', 'N/A'):.6f}")
            lines.append("")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        print(f"✅ Report saved to {output_path}")

