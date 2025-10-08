"""
Custom UNet with true bottleneck injection support for Cherry_Fusion_Net.

This module implements a custom UNet architecture that allows for true bottleneck
layer injection of frequency map information using cross-attention mechanisms.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class DownBlock(nn.Module):
    """Downsampling block for UNet encoder."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        self.stride = stride
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor (B, in_channels, H, W)
        Returns:
            Tuple of (output, skip_connection)
        """
        identity = self.downsample(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.relu(out)
        
        return out, x  # Return output and skip connection


class UpBlock(nn.Module):
    """Upsampling block for UNet decoder."""
    
    def __init__(self, in_channels: int, out_channels: int, skip_channels: int = 0):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor from previous layer
            skip: Skip connection from encoder
        Returns:
            Output tensor
        """
        x = self.upconv(x)
        
        # Concatenate skip connection
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        return x


class BottleneckCrossAttention(nn.Module):
    """Cross-attention module for bottleneck injection."""
    
    def __init__(self, bottleneck_dim: int, freq_dim: int, num_heads: int = 8):
        super().__init__()
        self.bottleneck_dim = bottleneck_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        
        # Project frequency map to bottleneck dimension
        self.freq_proj = nn.Linear(freq_dim, bottleneck_dim)
        
        # Cross-attention mechanism
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=bottleneck_dim,
            num_heads=num_heads,
            batch_first=True
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(bottleneck_dim)
        self.norm2 = nn.LayerNorm(bottleneck_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(bottleneck_dim, bottleneck_dim * 4),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck_dim * 4, bottleneck_dim)
        )
        
    def forward(self, bottleneck_feat: torch.Tensor, freq_map: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bottleneck_feat: Bottleneck features (B, bottleneck_dim, H, W)
            freq_map: Frequency map (B, C, F, T)
        Returns:
            Injected bottleneck features (B, bottleneck_dim, H, W)
        """
        B, D, H, W = bottleneck_feat.shape
        
        # Reshape bottleneck features for attention
        bottleneck_flat = bottleneck_feat.view(B, D, H * W).transpose(1, 2)  # (B, H*W, D)
        
        # Process frequency map
        B_freq, C, F, T = freq_map.shape
        freq_flat = freq_map.view(B_freq, C, F * T).transpose(1, 2)  # (B, F*T, C)
        freq_proj = self.freq_proj(freq_flat)  # (B, F*T, D)
        
        # Cross-attention: bottleneck queries, frequency keys/values
        attn_out, _ = self.cross_attn(
            query=bottleneck_flat,
            key=freq_proj,
            value=freq_proj
        )
        
        # Residual connection and layer norm
        bottleneck_flat = self.norm1(bottleneck_flat + attn_out)
        
        # Feed-forward network
        ffn_out = self.ffn(bottleneck_flat)
        bottleneck_flat = self.norm2(bottleneck_flat + ffn_out)
        
        # Reshape back to spatial format
        bottleneck_feat = bottleneck_flat.transpose(1, 2).view(B, D, H, W)
        
        return bottleneck_feat


class CustomUNetWithBottleneckInjection(nn.Module):
    """
    Custom UNet with true bottleneck injection support.
    
    Architecture:
    - Encoder: DownBlock1 -> DownBlock2 (bottleneck)
    - Bottleneck Injection: Cross-attention with frequency map
    - Decoder: UpBlock1 -> UpBlock2
    """
    
    def __init__(self, 
                 in_channels: int = 256,
                 out_channels: int = 256,
                 bottleneck_dim: int = 512,
                 freq_dim: int = 64,
                 num_heads: int = 8):
        super().__init__()
        
        # Encoder
        self.encoder1 = DownBlock(in_channels, 256, stride=2)  # 64x64 -> 32x32
        self.encoder2 = DownBlock(256, bottleneck_dim, stride=2)  # 32x32 -> 16x16 (bottleneck)
        
        # Bottleneck injection
        self.bottleneck_injection = BottleneckCrossAttention(
            bottleneck_dim=bottleneck_dim,
            freq_dim=freq_dim,
            num_heads=num_heads
        )
        
        # Decoder
        self.decoder1 = UpBlock(bottleneck_dim, 256, skip_channels=256)  # 16x16 -> 32x32
        self.decoder2 = UpBlock(256, out_channels, skip_channels=in_channels)  # 32x32 -> 64x64
        
    def forward(self, x: torch.Tensor, freq_map: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features (B, in_channels, H, W)
            freq_map: Frequency map (B, C, F, T)
        Returns:
            Output features (B, out_channels, H, W)
        """
        # Encoder
        e1, skip1 = self.encoder1(x)  # (B, 256, 32, 32)
        e2, skip2 = self.encoder2(e1)  # (B, bottleneck_dim, 16, 16) - bottleneck
        
        # 🎯 True bottleneck injection
        injected = self.bottleneck_injection(e2, freq_map)
        
        # Decoder
        d1 = self.decoder1(injected, skip1)  # (B, 256, 32, 32)
        d2 = self.decoder2(d1, skip2)  # (B, out_channels, 64, 64)
        
        return d2


class CompatibleCustomUNetPipeline(nn.Module):
    """
    Custom UNet pipeline compatible with Cherry_Fusion_Net.
    
    This replaces the diffusers UNet2DModel with our custom implementation
    that supports true bottleneck injection.
    """
    
    def __init__(self, 
                 fused_in_channels: int = 64,
                 fmri_out_channels: int = 30,
                 bottleneck_dim: int = 512,
                 freq_dim: int = 64,
                 num_heads: int = 8):
        super().__init__()
        
        # Pre-adapter: adapt fused channels to UNet input
        self.pre_adapter = nn.Conv2d(fused_in_channels, 256, kernel_size=1)
        
        # Custom UNet with bottleneck injection
        self.unet = CustomUNetWithBottleneckInjection(
            in_channels=256,
            out_channels=256,
            bottleneck_dim=bottleneck_dim,
            freq_dim=freq_dim,
            num_heads=num_heads
        )
        
        # fMRI decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, fmri_out_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
    def forward(self, fused_2d: torch.Tensor, frequency_map: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fused_2d: (B, fused_in_channels, H, W) - fused features from BranchAttentionFusion
            frequency_map: (B, C, F, T) - frequency spectrogram from eeg_preprocessor
        Returns:
            torch.Tensor: (B, fmri_out_channels, H, W) - generated fMRI
        """
        # Pre-adapter
        x = self.pre_adapter(fused_2d)  # (B, 256, H, W)
        
        # Custom UNet with true bottleneck injection
        x = self.unet(x, frequency_map)  # (B, 256, H, W)
        
        # Final fMRI decoding
        out = self.decoder(x)  # (B, fmri_out_channels, H, W)
        
        return out


if __name__ == "__main__":
    # Test the custom UNet
    B, C, H, W = 2, 64, 64, 64
    F, T = 32, 16
    
    # Create test inputs
    fused_2d = torch.randn(B, 64, H, W)
    freq_map = torch.randn(B, C, F, T)
    
    # Test custom UNet pipeline
    model = CompatibleCustomUNetPipeline(
        fused_in_channels=64,
        fmri_out_channels=30,
        bottleneck_dim=512,
        freq_dim=C,
        num_heads=8
    )
    
    # Forward pass
    output = model(fused_2d, freq_map)
    print(f"Input shape: {fused_2d.shape}")
    print(f"Frequency map shape: {freq_map.shape}")
    print(f"Output shape: {output.shape}")
    print("✅ Custom UNet with bottleneck injection works!")
