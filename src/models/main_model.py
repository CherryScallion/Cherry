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
    Top-level model with optional multi-branch feature extraction.
    When `use_branches` is False, the model reduces to freq_map -> UNet only.
    """
    def __init__(self, c_channels: int = None, hidden_dim: int = 64, fmri_channels: int = 30, 
                 config: dict = None):
        super().__init__()
        
        config = config or {}
        model_config = config.get('model', {})
        branch_config = model_config.get('branch_fusion', {})
        eeg_prep_config = model_config.get('eeg_preprocessing', {})
        
        standard_channels = load_standard_channels() or []
        if c_channels is None:
            self.c_channels = len(standard_channels) if standard_channels else 64
        else:
            self.c_channels = c_channels
        
        self.hidden_dim = hidden_dim
        self.use_branches = model_config.get('use_branches', True)
        self.use_branch_attention = model_config.get('use_branch_attention', True)
        self.enable_bottleneck = model_config.get('enable_bottleneck_injection', True)
        
        fusion_num_heads = branch_config.get('num_heads', 8)
        freq_map_channels = model_config.get('freq_map_channels', self.c_channels)
        bottleneck_dim = model_config.get('bottleneck_dim', hidden_dim)
        
        if self.use_branches:
            self.extractor = MultiBranchExtractor(c_channels=self.c_channels, hidden_dim=hidden_dim, config=config)
        else:
            self.extractor = None
        
        if self.use_branches and self.use_branch_attention:
            self.fusion = cross_attention.BranchAttentionFusion(hidden_dim=hidden_dim, num_heads=fusion_num_heads)
        else:
            self.fusion = None
        
        self.decoder = unet.ManualUNetPipeline(
            freq_map_channels=freq_map_channels,
            fmri_out_channels=fmri_channels,
            enable_bottleneck_injection=self.enable_bottleneck and self.fusion is not None,
            bottleneck_dim=bottleneck_dim,
            hidden_dim=hidden_dim
        )

    def forward(self, time_x: torch.Tensor, chan_x: torch.Tensor, freq_x: torch.Tensor, freq_map: torch.Tensor) -> torch.Tensor:
        branch_feats = None
        fused_features = None
        
        if self.use_branches and self.extractor is not None:
            branch_feats = self.extractor(chan_x, time_x, freq_x)
        
        if self.use_branch_attention and self.fusion is not None and branch_feats is not None:
            fused_features = self.fusion(branch_feats)
        
        out = self.decoder(freq_map, branch_feats, fused_features=fused_features)
        return out


def smoke_forward():
    # generate dummy tensors with reasonable shapes
    B, C = 1, 64
    time_x = torch.randn(B, C, 250)
    chan_x = torch.randn(B, C, 500)
    freq_x = torch.randn(B, C, 500)
    freq_map = torch.randn(B, C, 32, 16)
    model = CherryFusionNet(
        c_channels=C, 
        hidden_dim=64, 
        fmri_channels=30
    )
    model.eval()
    with torch.no_grad():
        y = model(time_x, chan_x, freq_x, freq_map)
    return y


if __name__ == "__main__":
    y = smoke_forward()
    print("Smoke output:", tuple(y.shape))


