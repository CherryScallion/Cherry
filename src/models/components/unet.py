"""
Fully manual UNet implementation for Cherry_Fusion_Net.
No external dependencies - completely self-contained implementation.

This module provides:
- Manual ResNet blocks
- Manual downsampling/upsampling blocks  
- Manual UNet architecture
- Manual EEG encoder/decoder
- Complete pipeline without any external library dependencies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


class ManualResNetBlock(nn.Module):
    """Manual ResNet block implementation."""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # Main convolution layers
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Activation - using SiLU to match diffusers implementation
        self.activation = nn.SiLU()
        
        # Skip connection
        if in_channels != out_channels or stride != 1:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride)
        else:
            self.skip_conv = None
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        residual = x
        
        # First conv block
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.activation(out)
        
        # Second conv block
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Skip connection
        if self.skip_conv is not None:
            residual = self.skip_conv(residual)
        
        out += residual
        out = self.activation(out)
        
        return out


class ManualDownBlock(nn.Module):
    """Manual downsampling block."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # ResNet block with stride=2 for downsampling
        self.resnet = ManualResNetBlock(in_channels, out_channels, stride=2)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with downsampling."""
        return self.resnet(x)


class ManualUpBlock(nn.Module):
    """Manual upsampling block."""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Upsampling
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        
        # ResNet block
        self.resnet = ManualResNetBlock(out_channels, out_channels)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with upsampling."""
        # Upsample
        x = self.upsample(x)
        
        # ResNet processing
        x = self.resnet(x)
        
        return x


class ManualUNet(nn.Module):
    """
    Fully manual UNet implementation.
    
    Architecture:
    - Input: (B, 256, 64, 64)
    - DownBlock1: (B, 256, 32, 32)
    - DownBlock2: (B, 512, 16, 16) - bottleneck
    - UpBlock1: (B, 256, 32, 32)
    - UpBlock2: (B, 256, 64, 64)
    - Output: (B, 256, 64, 64)
    """
    
    def __init__(self, 
                 in_channels: int = 256,
                 out_channels: int = 256,
                 bottleneck_channels: int = 512):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bottleneck_channels = bottleneck_channels
        
        # Input projection
        self.conv_in = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        
        # Down blocks
        self.down1 = ManualDownBlock(in_channels, in_channels)  # 256 -> 256, 64x64 -> 32x32
        self.down2 = ManualDownBlock(in_channels, bottleneck_channels)  # 256 -> 512, 32x32 -> 16x16
        
        # Middle block (bottleneck)
        self.middle = ManualResNetBlock(bottleneck_channels, bottleneck_channels)
        
        # Up blocks
        self.up1 = ManualUpBlock(bottleneck_channels, in_channels)  # 512 -> 256, 16x16 -> 32x32
        self.up2 = ManualUpBlock(in_channels, in_channels)  # 256 -> 256, 32x32 -> 64x64
        
        # Output projection
        self.conv_out = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, in_channels, H, W)
            
        Returns:
            Output tensor (B, out_channels, H, W)
        """
        # Input projection
        x = self.conv_in(x)
        
        # Down blocks
        x = self.down1(x)  # (B, 256, 32, 32)
        x = self.down2(x)  # (B, 512, 16, 16) - bottleneck
        
        # Middle block
        x = self.middle(x)  # (B, 512, 16, 16)
        
        # Up blocks
        x = self.up1(x)  # (B, 256, 32, 32)
        x = self.up2(x)  # (B, 256, 64, 64)
        
        # Output projection
        x = self.conv_out(x)  # (B, 256, 64, 64)
        
        return x


class ManualUNetWithBottleneckAccess(nn.Module):
    """
    Manual UNet with bottleneck access for true bottleneck injection.
    
    This UNet exposes the bottleneck layer for cross-attention injection,
    allowing external modules to inject information at the true bottleneck.
    """
    
    def __init__(self, 
                 in_channels: int = 256,
                 out_channels: int = 256,
                 bottleneck_channels: int = 512):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bottleneck_channels = bottleneck_channels
        
        # Input projection
        self.conv_in = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        
        # Down blocks
        self.down1 = ManualDownBlock(in_channels, in_channels)  # 256 -> 256, 64x64 -> 32x32
        self.down2 = ManualDownBlock(in_channels, bottleneck_channels)  # 256 -> 512, 32x32 -> 16x16
        
        # Middle block (bottleneck) - this will be accessible for injection
        self.middle = ManualResNetBlock(bottleneck_channels, bottleneck_channels)
        
        # Up blocks
        self.up1 = ManualUpBlock(bottleneck_channels, in_channels)  # 512 -> 256, 16x16 -> 32x32
        self.up2 = ManualUpBlock(in_channels, in_channels)  # 256 -> 256, 32x32 -> 64x64
        
        # Output projection
        self.conv_out = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
    def forward(self, x: torch.Tensor, bottleneck_injection_fn=None) -> torch.Tensor:
        """
        Forward pass with optional bottleneck injection.
        
        Args:
            x: Input tensor (B, in_channels, H, W)
            bottleneck_injection_fn: Optional function to inject information at bottleneck
            
        Returns:
            Output tensor (B, out_channels, H, W)
        """
        # Input projection
        x = self.conv_in(x)
        
        # Down blocks
        x = self.down1(x)  # (B, 256, 32, 32)
        x = self.down2(x)  # (B, 512, 16, 16) - bottleneck
        
        # Middle block
        x = self.middle(x)  # (B, 512, 16, 16)
        
        # 🎯 Bottleneck injection point
        if bottleneck_injection_fn is not None:
            x = bottleneck_injection_fn(x)
        
        # Up blocks
        x = self.up1(x)  # (B, 256, 32, 32)
        x = self.up2(x)  # (B, 256, 64, 64)
        
        # Output projection
        x = self.conv_out(x)  # (B, 256, 64, 64)
        
        return x


class ManualEEGEncoder(nn.Module):
    """Manual EEG encoder implementation."""
    
    def __init__(self, in_channels: int = 20, img_size: int = 64):
        super().__init__()
        self.img_size = img_size

        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=(1, 5), stride=(1, 2), padding=(0, 3)), 
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 5), stride=(1, 2), padding=(0, 3)), 
            nn.BatchNorm2d(64),
            nn.SiLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1), 
            nn.BatchNorm2d(128),
            nn.SiLU(),
        )
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Input: [B, 20, C, 249]
        x = self.conv1(x)  # [B, 32, C, 126]
        x = self.conv2(x)  # [B, 64, C, 64]
        x = self.conv3(x)  # [B, 128, C, 64]
        x = self.conv4(x)  # [B, 256, C, 64]
        
        # Resize to target spatial size
        _, _, H, W = x.shape
        if H != self.img_size or W != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bicubic')

        return x


class ManualfMRIDecoder(nn.Module):
    """Manual fMRI decoder implementation."""
    
    def __init__(self, in_channels: int = 256, out_channels: int = 30):
        super().__init__()
        
        # Convolutional layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.conv_out = nn.Conv2d(32, out_channels, kernel_size=3, stride=1, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Input: [B, 256, H, W]
        x = self.conv1(x)  # [B, 128, H, W]
        x = self.conv2(x)  # [B, 64, H, W]
        x = self.conv3(x)  # [B, 32, H, W]
        x = self.conv_out(x)  # [B, out_channels, H, W]
        x = self.sigmoid(x)
        
        return x


class ManualDiscriminator(nn.Module):
    """Manual discriminator implementation."""
    
    def __init__(self, in_channels: int = 30):
        super().__init__()
        
        self.model = nn.Sequential(
            # 64x64 -> 32x32
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),

            # 32x32 -> 16x16
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # 16x16 -> 8x8
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 8x8 -> 4x4
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 4x4 -> 1x1
            nn.Conv2d(128, 1, kernel_size=4, stride=1, padding=0),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(x)


class ManualEEG2fMRINet(nn.Module):
    """Manual EEG2fMRI network implementation."""
    
    def __init__(self, eeg_encoder, unet_module, fmri_decoder):
        super().__init__()
        self.eeg_encoder = eeg_encoder
        self.unet_module = unet_module
        self.fmri_decoder = fmri_decoder
    
    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Encode EEG
        enc_states = self.eeg_encoder(eeg)
        
        # Process through UNet
        enc_states = self.unet_module(enc_states)
        
        # Decode to fMRI
        out = self.fmri_decoder(enc_states)

        return out


class ManualUNetPipeline(nn.Module):
    """
    Manual UNet pipeline with correct architecture for Cherry_Fusion_Net.
    
    CORRECT ARCHITECTURE:
    - frequency_map as UNet Pipeline input (main processing path)
    - BranchAttentionFusion output injected at bottleneck layer (cross-attention)
    
    This design allows the UNet to process frequency information directly while
    leveraging multi-branch features through bottleneck injection for better fMRI generation.

    Args:
        freq_map_channels (int): channels from frequency map input (e.g., 64)
        fmri_out_channels (int): number of fMRI channels to predict (default 30)
        enable_bottleneck_injection (bool): whether to enable bottleneck injection (default True)
        bottleneck_dim (int): dimension for bottleneck injection (default 512)
        hidden_dim (int): hidden dimension for branch features (default 64)
    """
    
    def __init__(self, 
                 freq_map_channels: int = 64,  # Changed from fused_in_channels
                 fmri_out_channels: int = 30,
                 enable_bottleneck_injection: bool = True,
                 bottleneck_dim: int = 512,
                 hidden_dim: int = 64):
        super().__init__()
        
        self.enable_bottleneck_injection = enable_bottleneck_injection
        self.bottleneck_dim = bottleneck_dim
        self.hidden_dim = hidden_dim
        self._bottleneck_spatial = 16  # ManualUNetWithBottleneckAccess downsamples to 16x16
        
        # Pre-adapter: adapt frequency map channels to UNet input
        self.pre_adapter = nn.Conv2d(freq_map_channels, 256, kernel_size=1)
        
        # Manual UNet with bottleneck access
        self.unet = ManualUNetWithBottleneckAccess(
            in_channels=256,
            out_channels=256,
            bottleneck_channels=bottleneck_dim
        )
        
        # Bottleneck injection modules
        self.fused_adapter = None
        self.branch_injection = None
        self.freq_injection = None
        if enable_bottleneck_injection:
            from .cross_attention import BottleneckCrossAttention, BottleneckFrequencyFusion
            
            self.branch_injection = BottleneckCrossAttention(
                bottleneck_dim=bottleneck_dim,
                hidden_dim=hidden_dim,
                num_heads=8,
                dropout=0.1
            )
            
            self.freq_injection = BottleneckFrequencyFusion(
                bottleneck_dim=bottleneck_dim,
                freq_dim=freq_map_channels,
                num_heads=8,
                dropout=0.1
            )
            self.fused_adapter = nn.Sequential(
                nn.AdaptiveAvgPool2d((self._bottleneck_spatial, self._bottleneck_spatial)),
                nn.Conv2d(hidden_dim, bottleneck_dim, kernel_size=1),
                nn.SiLU()
            )
        
        # fMRI decoder
        self.decoder = ManualfMRIDecoder(in_channels=256, out_channels=fmri_out_channels)

    def forward(self, 
                frequency_map: torch.Tensor,
                branch_feats: Dict[str, torch.Tensor] = None,
                fused_features: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass with correct architecture:
        - frequency_map as UNet Pipeline input
        - BranchAttentionFusion output injected at bottleneck layer
        
        Args:
            frequency_map: (B, C, F, T) - frequency spectrogram as UNet input
            branch_feats: Dict with 'chan', 'time', 'freq' keys containing branch features
            fused_features: (B, hidden_dim, H, W) - fused 2D features from BranchAttentionFusion
            
        Returns:
            torch.Tensor: (B, fmri_out_channels, H, W) - generated fMRI
        """
        # Use frequency_map as UNet input (after preprocessing)
        # Convert frequency_map to appropriate format for UNet
        B, C, F, T = frequency_map.shape
        
        # Resize frequency_map to match expected fMRI output size (64x64)
        # This ensures UNet output matches the target fMRI dimensions
        x = torch.nn.functional.adaptive_avg_pool2d(frequency_map, (64, 64))  # Resize to (B, C, 64, 64)
        
        # Pre-adapter to match UNet input channels
        x = self.pre_adapter(x)  # (B, 256, 64, 64)
        
        # Define bottleneck injection function for BranchAttentionFusion output
        def bottleneck_injection_fn(bottleneck_feat):
            """Inject BranchAttentionFusion output at the bottleneck layer."""
            if not self.enable_bottleneck_injection:
                return bottleneck_feat
            
            enhanced = bottleneck_feat
            
            # Inject fused 2D features (BranchAttentionFusion output) after projecting to bottleneck
            if fused_features is not None and self.fused_adapter is not None:
                fused_down = self.fused_adapter(fused_features)
                if fused_down.shape[-2:] != enhanced.shape[-2:]:
                    fused_down = F.interpolate(fused_down, size=enhanced.shape[-2:], mode='bilinear', align_corners=False)
                enhanced = enhanced + fused_down
            
            # Inject branch features (dictionary of 1D features)
            if branch_feats is not None and self.branch_injection is not None:
                enhanced = self.branch_injection(enhanced, branch_feats)
            
            # Inject raw frequency map context via cross-attention for stability
            if self.freq_injection is not None:
                enhanced = self.freq_injection(enhanced, frequency_map)
            
            return enhanced
        
        # Manual UNet processing with bottleneck injection
        x = self.unet(x, bottleneck_injection_fn=bottleneck_injection_fn)  # (B, 256, H, W)
        
        # Final fMRI decoding
        out = self.decoder(x)  # (B, fmri_out_channels, H, W)
        
        return out


# Factory functions for backward compatibility
def create_unet(in_channels: int = 256, out_channels: int = 256) -> ManualUNet:
    """Factory function to create manual UNet."""
    return ManualUNet(
        in_channels=in_channels,
        out_channels=out_channels,
        bottleneck_channels=512
    )


# Backward compatibility aliases
UNet2DModel = ManualUNet
EEGEncoder = ManualEEGEncoder
fMRIDecoder = ManualfMRIDecoder
Discriminator = ManualDiscriminator
EEG2fMRINet = ManualEEG2fMRINet
CompatibleUNetPipeline = ManualUNetPipeline


if __name__ == "__main__":
    # Test the manual implementation
    print("🧪 Testing Manual UNet Implementation")
    print("=" * 50)
    
    # Test parameters
    B, C, H, W = 2, 64, 64, 64
    F, T = 32, 16
    
    # Create test inputs
    fused_2d = torch.randn(B, 64, H, W)
    freq_map = torch.randn(B, C, F, T)
    
    print(f"Input shapes:")
    print(f"  fused_2d: {fused_2d.shape}")
    print(f"  freq_map: {freq_map.shape}")
    
    # Test manual UNet pipeline
    pipeline = ManualUNetPipeline(
        freq_map_channels=C,
        fmri_out_channels=30,
        enable_bottleneck_injection=True,
        bottleneck_dim=64,
        hidden_dim=64
    )
    
    # Forward pass
    with torch.no_grad():
        output = pipeline(freq_map, branch_feats=None, fused_features=fused_2d)
        print(f"Output shape: {output.shape}")
    
    # Parameter count
    total_params = sum(p.numel() for p in pipeline.parameters())
    print(f"Total parameters: {total_params:,}")
    
    print("✅ Manual UNet implementation working correctly!")