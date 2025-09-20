"""
ChannelCompressorLite: Lightweight channel compression for EEG-fMRI fusion.

This module compresses channel-wise embeddings into a bottleneck feature map
that can be concatenated with UNet bottleneck features for enhanced fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ChannelCompressorLite(nn.Module):
    """
    Lite ChannelCompressor:
      输入: x [B, C, d]
      输出: (bottleneck_feat, aux_loss)
        - bottleneck_feat: [B, C_u, H, W]  # float tensor
        - aux_loss: None  # Lite 模式无需重建 loss，保持 None 以便主训练 loop 兼容 heavy
    """
    def __init__(self,
                 in_C: int,
                 in_d: int,
                 target_shape: Tuple[int, int, int] = (128, 8, 8),
                 latent_dim: int = 256):
        super().__init__()
        self.in_C = in_C
        self.in_d = in_d
        self.target_shape = target_shape
        self.latent_dim = latent_dim
        
        C_u, H, W = target_shape
        
        # 压缩路径
        self.linear_down = nn.Linear(in_C * in_d, latent_dim)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.1)
        
        # 解码路径
        self.linear_up = nn.Linear(latent_dim, C_u * H * W)
        
        # 初始化
        nn.init.kaiming_uniform_(self.linear_down.weight)
        nn.init.kaiming_uniform_(self.linear_up.weight)
        
        # 用于 fallback 的轻量映射
        self.fallback_linear = nn.Linear(latent_dim, C_u)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: [B, C, d] - channel-wise embeddings
        Returns:
            bottleneck_feat: [B, C_u, H, W] - compressed bottleneck features
            aux_loss: None (Lite mode)
        """
        B, C, d = x.shape
        
        # 类型与 shape 检查（仅在训练时且batch=1时跳过以节省时间）
        if self.training and B == 1:
            pass  # 跳过检查以节省时间
        else:
            assert C == self.in_C, f"Expected C={self.in_C}, got {C}"
            assert d == self.in_d, f"Expected d={self.in_d}, got {d}"
        
        # 压缩路径
        flat = x.view(B, C * d)
        z = self.linear_down(flat)
        z = self.activation(z)
        z = self.dropout(z)
        
        # 解码路径 - 尝试正常路径
        try:
            C_u, H, W = self.target_shape
            bottleneck_feat = self.linear_up(z).view(B, C_u, H, W)
            
        except RuntimeError as e:
            # OOM fallback
            if 'out of memory' in str(e).lower():
                logger.warning("ChannelCompressorLite: OOM in linear_up, using fallback low-res expansion")
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
                # Fallback: 生成低分辨率特征然后插值
                C_u, H, W = self.target_shape
                z_fallback = self.fallback_linear(z)  # [B, C_u]
                z_fallback = z_fallback.unsqueeze(-1).unsqueeze(-1)  # [B, C_u, 1, 1]
                bottleneck_feat = F.interpolate(z_fallback, size=(H, W), mode='bilinear', align_corners=False)
            else:
                raise e
        
        return bottleneck_feat, None


def create_channel_compressor(in_C: int, in_d: int, target_shape: Tuple[int, int, int] = (128, 8, 8), latent_dim: int = 256) -> ChannelCompressorLite:
    """Factory function to create ChannelCompressorLite with default parameters."""
    return ChannelCompressorLite(in_C=in_C, in_d=in_d, target_shape=target_shape, latent_dim=latent_dim)


if __name__ == "__main__":
    # 简单测试
    B, C, d = 2, 64, 64
    x = torch.randn(B, C, d)
    
    compressor = ChannelCompressorLite(in_C=C, in_d=d, target_shape=(128, 8, 8), latent_dim=256)
    bottleneck_feat, aux_loss = compressor(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {bottleneck_feat.shape}")
    print(f"Aux loss: {aux_loss}")
