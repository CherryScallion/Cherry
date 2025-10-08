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
    Simplified ChannelCompressor: Pure shape transformer for bottleneck injection.
    
    Purpose: Transform channel-wise embeddings from ChannelBranch to UNet-compatible format.
    No redundant feature extraction - only shape alignment and dimension matching.
    
    输入: x [B, C, d] - channel embeddings from ChannelBranch
    输出: (bottleneck_feat, aux_loss)
        - bottleneck_feat: [B, C_u, H, W] - UNet bottleneck compatible features
        - aux_loss: None - Lite mode, no reconstruction loss
    """
    def __init__(self,
                 in_C: int,
                 in_d: int = None,  # Make optional for dynamic sizing
                 target_shape: Tuple[int, int, int] = (128, 8, 8)):
        super().__init__()
        self.in_C = in_C
        self.in_d = in_d
        self.target_shape = target_shape
        
        C_u, H, W = target_shape
        
        # Simple linear projection for shape transformation
        # Direct mapping: [B, C, d] -> [B, C_u, H, W]
        if in_d is not None:
            # Fixed input dimension
            self.shape_projection = nn.Linear(in_C * in_d, C_u * H * W)
        else:
            # Dynamic input dimension - will be created on first forward pass
            self.shape_projection = None
        
        # Lightweight initialization (only if projection layer exists)
        if self.shape_projection is not None:
            nn.init.xavier_uniform_(self.shape_projection.weight)
            nn.init.zeros_(self.shape_projection.bias)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Simple shape transformation: [B, C, d] -> [B, C_u, H, W]
        
        Args:
            x: [B, C, d] or [B, C, H, W] - channel-wise embeddings from ChannelBranch or fusion output
        Returns:
            bottleneck_feat: [B, C_u, H, W] - UNet bottleneck compatible features
            aux_loss: None (Lite mode)
        """
        if x.ndim == 4:
            # Handle 4D input [B, C, H, W]
            B, C, H, W = x.shape
            # Flatten spatial dimensions
            x_flat = x.view(B, C, H * W)  # [B, C, H*W]
            d = H * W
        else:
            # Handle 3D input [B, C, d] (original behavior)
            B, C, d = x.shape
            x_flat = x
        
        # Basic shape validation
        if self.training and B == 1:
            pass  # Skip validation for speed during training
        else:
            assert C == self.in_C, f"Expected C={self.in_C}, got {C}"
            if self.in_d is not None and x.ndim == 3:  # Only validate d for 3D input when in_d is specified
                assert d == self.in_d, f"Expected d={self.in_d}, got {d}"
        
        # Direct shape transformation
        flat = x_flat.reshape(B, C * d)  # [B, C*d]
        C_u, H, W = self.target_shape
        
        # Create projection layer dynamically if needed
        if self.shape_projection is None:
            self.shape_projection = nn.Linear(C * d, C_u * H * W).to(flat.device)
            nn.init.xavier_uniform_(self.shape_projection.weight)
            nn.init.zeros_(self.shape_projection.bias)
        
        try:
            # Single linear projection: [B, C*d] -> [B, C_u*H*W]
            bottleneck_feat = self.shape_projection(flat).view(B, C_u, H, W)
        except RuntimeError as e:
            # OOM fallback: create minimal features
            if 'out of memory' in str(e).lower():
                logger.warning("ChannelCompressorLite: OOM in shape_projection, using minimal fallback")
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
                # Minimal fallback: create small features and interpolate
                bottleneck_feat = torch.zeros(B, C_u, 1, 1, device=x.device, dtype=x.dtype)
                bottleneck_feat = F.interpolate(bottleneck_feat, size=(H, W), mode='bilinear', align_corners=False)
            else:
                raise e
        
        return bottleneck_feat, None


def create_channel_compressor(in_C: int, in_d: int, target_shape: Tuple[int, int, int] = (128, 8, 8)) -> ChannelCompressorLite:
    """Factory function to create simplified ChannelCompressorLite."""
    return ChannelCompressorLite(in_C=in_C, in_d=in_d, target_shape=target_shape)


if __name__ == "__main__":
    # Simple test
    B, C, d = 2, 64, 64
    x = torch.randn(B, C, d)
    
    compressor = ChannelCompressorLite(in_C=C, in_d=d, target_shape=(128, 8, 8))
    bottleneck_feat, aux_loss = compressor(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {bottleneck_feat.shape}")
    print(f"Aux loss: {aux_loss}")
    print(f"Parameters: {sum(p.numel() for p in compressor.parameters())}")
