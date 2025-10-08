"""
Attention-based fusion module for three branch features.
Now supports both early fusion and bottleneck layer fusion.
"""

from typing import Optional, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import warnings
class BranchAttentionFusion(nn.Module):
    """
    Attention-based fusion module for three branch features.
    
    Input expects a dict with keys 'chan', 'time', 'freq' where:
    - chan: (B, D, T1) - Channel branch features
    - time: (B, D, T2) - Time branch features  
    - freq: (B, D, F, T3) - Frequency branch features
    
    The module uses multi-head attention to learn cross-branch relationships
    and outputs fused features ready for UNet processing.
    """
class BranchAttentionFusion(nn.Module):
    """
    Attention-based fusion module for three branch features.
    
    Input expects a dict with keys 'chan', 'time', 'freq' where:
    - chan: (B, D, T1) - Channel branch features
    - time: (B, D, T2) - Time branch features  
    - freq: (B, D, F, T3) - Frequency branch features
    
    The module uses multi-head attention to learn cross-branch relationships
    and outputs fused features ready for UNet processing.
    """
    def __init__(self, hidden_dim: int = 64, num_heads: int = 8, dropout: float = 0.1, config: dict = None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Load config with defaults
        if config is None:
            config = {}
        
        model_config = config.get('model', {})
        branch_fusion_config = model_config.get('branch_fusion', {})
        spatial_dim = branch_fusion_config.get('spatial_dim', 64)
        
        # Project each branch to common dimension
        self.chan_proj = nn.Linear(hidden_dim, hidden_dim)
        self.time_proj = nn.Linear(hidden_dim, hidden_dim)
        self.freq_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Multi-head attention for branch fusion
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Output projection to 2D feature map
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Store spatial dimension for reshaping
        self.spatial_dim = spatial_dim
        
    def _align_time_dimensions(self, feats: dict) -> tuple:
        """Align time dimensions across branches using adaptive pooling."""
        chan = feats.get('chan', None)  # (B, D, T1)
        time = feats.get('time', None)  # (B, D, T2)
        freq = feats.get('freq', None)  # (B, D, T3)
        
        # Handle frequency branch - no pooling needed for 1D frequency data
        if freq is not None:
            # freq is already (B, D, T) - no pooling needed
            pass
        
        # Find maximum time dimension
        time_dims = []
        if chan is not None:
            time_dims.append(chan.size(-1))
        if time is not None:
            time_dims.append(time.size(-1))
        if freq is not None:
            time_dims.append(freq.size(-1))
        
        if not time_dims:
            raise ValueError("At least one branch feature must be provided")
        
        max_time = max(time_dims)
        
        # Align all branches to max_time
        aligned_feats = {}
        if chan is not None:
            if chan.size(-1) != max_time:
                chan = F.adaptive_avg_pool1d(chan, max_time)
            aligned_feats['chan'] = chan
        
        if time is not None:
            if time.size(-1) != max_time:
                time = F.adaptive_avg_pool1d(time, max_time)
            aligned_feats['time'] = time
            
        if freq is not None:
            if freq.size(-1) != max_time:
                freq = F.adaptive_avg_pool1d(freq, max_time)
            aligned_feats['freq'] = freq
            
        return aligned_feats, max_time
    
    def forward(self, feats: dict) -> torch.Tensor:
        """
        Args:
            feats: Dict with 'chan', 'time', 'freq' keys containing branch features
        Returns:
            fused_features: Tensor (B, hidden_dim, H, W) ready for UNet
        """
        # Align time dimensions
        aligned_feats, max_time = self._align_time_dimensions(feats)
        
        # Collect and project features
        branch_features = []
        if 'chan' in aligned_feats:
            chan_feat = aligned_feats['chan']  # (B, D, T)
            chan_feat = chan_feat.transpose(1, 2)  # (B, T, D)
            chan_feat = self.chan_proj(chan_feat)  # (B, T, hidden_dim)
            branch_features.append(chan_feat)
            
        if 'time' in aligned_feats:
            time_feat = aligned_feats['time']  # (B, D, T)
            time_feat = time_feat.transpose(1, 2)  # (B, T, D)
            time_feat = self.time_proj(time_feat)  # (B, T, hidden_dim)
            branch_features.append(time_feat)
            
        if 'freq' in aligned_feats:
            freq_feat = aligned_feats['freq']  # (B, D, T)
            freq_feat = freq_feat.transpose(1, 2)  # (B, T, D)
            freq_feat = self.freq_proj(freq_feat)  # (B, T, hidden_dim)
            branch_features.append(freq_feat)
        
        if not branch_features:
            raise ValueError("No valid branch features provided")
        
        # Concatenate branch features along sequence dimension
        # Each branch contributes T tokens, so we get (B, num_branches*T, hidden_dim)
        fused_input = torch.cat(branch_features, dim=1)  # (B, num_branches*T, hidden_dim)
        
        # Apply multi-head attention
        attn_out, _ = self.attention(fused_input, fused_input, fused_input)
        
        # Residual connection and layer norm
        fused_input = self.norm1(fused_input + attn_out)
        
        # Feed-forward network
        ffn_out = self.ffn(fused_input)
        fused_input = self.norm2(fused_input + ffn_out)
        
        # Output projection
        fused_input = self.output_proj(fused_input)  # (B, num_branches*T, hidden_dim)
        
        # Reshape to 2D feature map for UNet
        # Assume we want a square feature map: H*W = num_branches*T
        B, seq_len, hidden_dim = fused_input.shape
        H = W = int(math.sqrt(seq_len))
        
        # If not perfect square, pad to next square
        # Calculate spatial dimensions (match fMRI dimensions from config)
        H = self.spatial_dim  # Use config value
        W = self.spatial_dim  # Use config value
        if H * W != seq_len:
            pad_len = H * W - seq_len
            if pad_len > 0:
                padding = torch.zeros(B, pad_len, hidden_dim, device=fused_input.device, dtype=fused_input.dtype)
                fused_input = torch.cat([fused_input, padding], dim=1)
            else:
                # Truncate if too long
                fused_input = fused_input[:, :H*W, :]
        
        # Reshape to (B, hidden_dim, H, W)
        fused_2d = fused_input.transpose(1, 2).view(B, hidden_dim, H, W)
        
        return fused_2d


class BottleneckCrossAttention(nn.Module):
    """
    Cross-attention module for bottleneck layer injection.
    
    This module performs cross-attention between:
    - Query: Bottleneck features from UNet (B, bottleneck_dim, H, W)
    - Key/Value: Branch features from multi-branch extractor (B, hidden_dim, T)
    
    The cross-attention allows the UNet bottleneck to leverage multi-branch
    information for better fMRI generation.
    """
    
    def __init__(self, 
                 bottleneck_dim: int = 512,
                 hidden_dim: int = 64,
                 num_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        
        self.bottleneck_dim = bottleneck_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        
        # Project branch features to bottleneck dimension
        self.branch_proj = nn.Linear(hidden_dim, bottleneck_dim)
        
        # Cross-attention mechanism
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=bottleneck_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(bottleneck_dim)
        self.norm2 = nn.LayerNorm(bottleneck_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(bottleneck_dim, bottleneck_dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim * 4, bottleneck_dim),
            nn.Dropout(dropout)
        )
        
        # Output projection
        self.output_proj = nn.Linear(bottleneck_dim, bottleneck_dim)
        
    def forward(self, 
                bottleneck_feat: torch.Tensor, 
                branch_feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward pass with cross-attention between bottleneck and branch features.
        
        Args:
            bottleneck_feat: Bottleneck features (B, bottleneck_dim, H, W)
            branch_feats: Dict with 'chan', 'time', 'freq' keys containing branch features
            
        Returns:
            Enhanced bottleneck features (B, bottleneck_dim, H, W)
        """
        B, D, H, W = bottleneck_feat.shape
        
        # Reshape bottleneck features for attention: (B, bottleneck_dim, H, W) -> (B, H*W, bottleneck_dim)
        bottleneck_flat = bottleneck_feat.view(B, D, H * W).transpose(1, 2)  # (B, H*W, bottleneck_dim)
        
        # Process branch features
        branch_features = []
        if 'chan' in branch_feats:
            chan_feat = branch_feats['chan']  # (B, hidden_dim, T)
            chan_feat = chan_feat.transpose(1, 2)  # (B, T, hidden_dim)
            chan_feat = self.branch_proj(chan_feat)  # (B, T, bottleneck_dim)
            branch_features.append(chan_feat)
            
        if 'time' in branch_feats:
            time_feat = branch_feats['time']  # (B, hidden_dim, T)
            time_feat = time_feat.transpose(1, 2)  # (B, T, hidden_dim)
            time_feat = self.branch_proj(time_feat)  # (B, T, bottleneck_dim)
            branch_features.append(time_feat)
            
        if 'freq' in branch_feats:
            freq_feat = branch_feats['freq']  # (B, hidden_dim, T)
            freq_feat = freq_feat.transpose(1, 2)  # (B, T, hidden_dim)
            freq_feat = self.branch_proj(freq_feat)  # (B, T, bottleneck_dim)
            branch_features.append(freq_feat)
        
        if not branch_features:
            # If no branch features, return original bottleneck features
            return bottleneck_feat
        
        # Concatenate branch features
        branch_concat = torch.cat(branch_features, dim=1)  # (B, num_branches*T, bottleneck_dim)
        
        # Cross-attention: bottleneck queries, branch keys/values
        attn_out, _ = self.cross_attn(
            query=bottleneck_flat,
            key=branch_concat,
            value=branch_concat
        )
        
        # Residual connection and layer norm
        bottleneck_flat = self.norm1(bottleneck_flat + attn_out)
        
        # Feed-forward network
        ffn_out = self.ffn(bottleneck_flat)
        bottleneck_flat = self.norm2(bottleneck_flat + ffn_out)
        
        # Output projection
        bottleneck_flat = self.output_proj(bottleneck_flat)  # (B, H*W, bottleneck_dim)
        
        # Reshape back to spatial format: (B, H*W, bottleneck_dim) -> (B, bottleneck_dim, H, W)
        bottleneck_feat = bottleneck_flat.transpose(1, 2).view(B, D, H, W)
        
        return bottleneck_feat


class BottleneckFrequencyFusion(nn.Module):
    """
    Frequency map fusion module for bottleneck layer injection.
    
    This module processes frequency map information and injects it into
    the UNet bottleneck layer using cross-attention.
    """
    
    def __init__(self, 
                 bottleneck_dim: int = 512,
                 freq_dim: int = 64,
                 num_heads: int = 8,
                 dropout: float = 0.1):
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
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(bottleneck_dim)
        self.norm2 = nn.LayerNorm(bottleneck_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(bottleneck_dim, bottleneck_dim * 4),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim * 4, bottleneck_dim),
            nn.Dropout(dropout)
        )
        
        # Output projection
        self.output_proj = nn.Linear(bottleneck_dim, bottleneck_dim)
        
    def forward(self, 
                bottleneck_feat: torch.Tensor, 
                freq_map: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with frequency map bottleneck fusion.
        
        Args:
            bottleneck_feat: Bottleneck features (B, bottleneck_dim, H, W)
            freq_map: Frequency map (B, C, F, T)
            
        Returns:
            Enhanced bottleneck features (B, bottleneck_dim, H, W)
        """
        B, D, H, W = bottleneck_feat.shape
        B_freq, C, F, T = freq_map.shape
        
        # Reshape bottleneck features for attention: (B, bottleneck_dim, H, W) -> (B, H*W, bottleneck_dim)
        bottleneck_flat = bottleneck_feat.view(B, D, H * W).transpose(1, 2)  # (B, H*W, bottleneck_dim)
        
        # Process frequency map: (B, C, F, T) -> (B, F*T, C) -> (B, F*T, bottleneck_dim)
        freq_flat = freq_map.view(B_freq, C, F * T).transpose(1, 2)  # (B, F*T, C)
        freq_proj = self.freq_proj(freq_flat)  # (B, F*T, bottleneck_dim)
        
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
        
        # Output projection
        bottleneck_flat = self.output_proj(bottleneck_flat)  # (B, H*W, bottleneck_dim)
        
        # Reshape back to spatial format: (B, H*W, bottleneck_dim) -> (B, bottleneck_dim, H, W)
        bottleneck_feat = bottleneck_flat.transpose(1, 2).view(B, D, H, W)
        
        return bottleneck_feat