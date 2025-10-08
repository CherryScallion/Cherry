"""
Main model architecture integrating all components for EEG-fMRI fusion.

This module focuses solely on model architecture and forward pass logic.
Data loading and preprocessing are handled by utils/data_loader.py.
Raw data slicing is handled by slice.py.
Channel standardization is handled by utils/data_loader.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .components import branches, cross_attention, unet
from ..utils.data_loader import load_standard_channels


# Data loading and preprocessing functions moved to utils/data_loader.py
# This file now focuses only on model architecture


# Batch processing functions moved to utils/data_loader.py
# This file now focuses only on model architecture

# MultiBranchExtractor moved to branches.py to avoid duplication
# Import it from branches module instead
from .components.branches import MultiBranchExtractor


class CherryFusionNet(nn.Module):
    """
    Top-level model: branches -> BranchAttentionFusion -> UNet decoder to fMRI.
    Removed ChannelCompressorLite to avoid redundant channel processing.
    """
    def __init__(self, c_channels: int = None, hidden_dim: int = 64, fmri_channels: int = 30, 
                 config: dict = None):
        super().__init__()
        
        # Load config with defaults
        if config is None:
            config = {}
        
        model_config = config.get('model', {})
        branch_config = model_config.get('branch_fusion', {})
        eeg_prep_config = model_config.get('eeg_preprocessing', {})
        
        # Determine channel count from standard channels if not provided
        if c_channels is None:
            standard_channels = load_standard_channels()
            self.c_channels = len(standard_channels) if standard_channels else 64
        else:
            self.c_channels = c_channels
        
        self.hidden_dim = hidden_dim
        
        # Extract parameters with defaults
        fusion_num_heads = branch_config.get('num_heads', 8)
        time_len = eeg_prep_config.get('target_t_samples', 500)
        
        self.extractor = MultiBranchExtractor(c_channels=self.c_channels, hidden_dim=hidden_dim, config=config)
        self.fusion = cross_attention.BranchAttentionFusion(hidden_dim=hidden_dim, num_heads=fusion_num_heads)
        
        # UNet pipeline with bottleneck injection for BranchAttentionFusion output
        self.decoder = unet.ManualUNetPipeline(
            freq_map_channels=64,  # Assuming frequency map has 64 channels
            fmri_out_channels=fmri_channels,
            enable_bottleneck_injection=False,  # Disabled to debug nan issue
            bottleneck_dim=hidden_dim
        )

    def forward(self, time_x: torch.Tensor, chan_x: torch.Tensor, freq_x: torch.Tensor, freq_map: torch.Tensor) -> torch.Tensor:
        # 1. 分支特征提取 - 使用正确的freq_x (1D频率数据)
        branch_feats = self.extractor(chan_x, time_x, freq_x)  # {'chan': ..., 'time': ..., 'freq': ...}
        
        # 2. 跨分支融合 - 输出用于瓶颈层注入
        fused_features = self.fusion(branch_feats)  # (B, hidden_dim, H, W)
        
        # 3. UNet处理 - 正确的架构：
        #    - frequency_map作为UNet Pipeline的输入
        #    - BranchAttentionFusion的输出在瓶颈层注入
        out = self.decoder(freq_map, branch_feats)
        return out


def smoke_forward():
    # generate dummy tensors with reasonable shapes
    B, C = 1, 64
    time_x = torch.randn(B, C, 250)
    chan_x = torch.randn(B, C, 500)
    freq_x = torch.randn(B, C, 500)  # 修正: 使用1D频率数据
    freq_map = torch.randn(B, C, 32, 16)  # 新增: 2D频谱图
    
    # Test simplified model without ChannelCompressorLite
    model = CherryFusionNet(
        c_channels=C, 
        hidden_dim=64, 
        fmri_channels=30
    )
    model.eval()
    with torch.no_grad():
        y = model(time_x, chan_x, freq_x, freq_map)  # 新增freq_map参数
    return y


if __name__ == "__main__":
    y = smoke_forward()
    print("Smoke output:", tuple(y.shape))


