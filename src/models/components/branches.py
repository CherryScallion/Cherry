"""
CNN and self-attention branches for EEG and fMRI processing.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class TimeBranch(nn.Module):
	"""Optimized TimeBranch for temporal modeling with reduced complexity.

	Pipeline:
	- Single 1D conv layer for feature extraction
	- Lightweight TransformerEncoder for temporal modeling
	- Reduced positional encoding buffer
	Output shape: (hidden_dim, T) - optimized for efficiency
	"""
	def __init__(self, in_channels:int, hidden_dim:int=64, n_layers:int=2, n_heads:int=4, dropout:float=0.1):
		super().__init__()
		self.in_channels = in_channels
		self.hidden_dim = hidden_dim

		# ensure transformer head divisibility
		assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"

		# Single conv layer for feature extraction (removed redundant proj layer)
		self.conv = nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1)
		self.bn = nn.BatchNorm1d(hidden_dim)
		self.relu = nn.ReLU(inplace=True)

		# Lightweight transformer encoder
		# [CRITICAL FIX] use Pre-LN transformer to improve stability under mixed-precision
		encoder_layer = nn.TransformerEncoderLayer(
			d_model=hidden_dim, 
			nhead=n_heads, 
			dim_feedforward=hidden_dim*2,  # Reduced from hidden_dim*4
			dropout=dropout, 
			activation='relu',
			norm_first=True
		)
		self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

		# Reduced positional encoding buffer (512 instead of 2048)
		self.register_buffer('pos_emb', self._build_sinusoidal_pos_emb(max_len=512, d=hidden_dim))


	def _build_sinusoidal_pos_emb(self, max_len, d):
		pe = torch.zeros(max_len, d)
		position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
		div_term = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
		pe[:, 0::2] = torch.sin(position * div_term)
		pe[:, 1::2] = torch.cos(position * div_term)
		# shape (max_len, d)
		return pe

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: (B, C, T) - Batch of EEG data
		B, C, T = x.shape
		
		# Single conv layer for feature extraction
		h = self.conv(x)  # (B, hidden_dim, T)
		h = self.bn(h)
		h = self.relu(h)

		# prepare for transformer: (T, B, hidden_dim)
		h_t = h.permute(2, 0, 1)
		# add positional encoding along T
		pos = self.pos_emb[:T].unsqueeze(1)  # (T,1,hidden_dim)
		h_t = h_t + pos.to(h_t.dtype)
		h_out = self.transformer(h_t)  # (T, B, hidden_dim)
		h_out = h_out.permute(1, 2, 0)  # (B, hidden_dim, T)
		
		# Return batch output: (B, hidden_dim, T)
		return h_out


class ChannelBranch(nn.Module):
	"""ChannelBranch processes inputs shaped (B, C, T=500) to capture EEG channel relationships.

	Strategy:
	- Use multi-head attention to capture relationships between EEG channels
	- Channel dimension serves as sequence length for attention mechanism
	- Each EEG channel becomes a token in the attention sequence
	- Output: (B, hidden_dim, T) - channel-processed features
	"""
	def __init__(self, in_channels:int, hidden_dim:int=64, n_heads:int=4, dropout:float=0.1):
		super().__init__()
		self.in_channels = in_channels
		self.hidden_dim = hidden_dim
		self.n_heads = n_heads
		
		# Ensure hidden_dim is divisible by n_heads
		assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"
		
		# Project each channel to hidden_dim for each time point
		# This creates channel-wise features that can be used for attention
		self.channel_proj = nn.Conv1d(in_channels, hidden_dim, kernel_size=1)
		self.bn = nn.BatchNorm1d(hidden_dim)
		self.relu = nn.ReLU()
		
		# Multi-head attention over channels (sequence length = C)
		self.mha = nn.MultiheadAttention(
			embed_dim=hidden_dim, 
			num_heads=n_heads, 
			batch_first=True, 
			dropout=dropout
		)
		
		# Layer normalization for attention output
		self.layernorm = nn.LayerNorm(hidden_dim)
		
		# Lightweight feed-forward network for each channel
		self.ffn = nn.Sequential(
			nn.Linear(hidden_dim, hidden_dim * 2),  # Reduced from hidden_dim * 4
			nn.ReLU(inplace=True),
			nn.Dropout(dropout),
			nn.Linear(hidden_dim * 2, hidden_dim),  # Reduced from hidden_dim * 4
			nn.Dropout(dropout)
		)
		self.ffn_layernorm = nn.LayerNorm(hidden_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		"""
		Args:
			x: (B, C, T) - Batch of EEG data where C is number of channels, T is time points
		Returns:
			(B, hidden_dim, T) - Batch of channel-processed features
		"""
		B, C, T = x.shape
		
		# Reshape to prepare for channel attention: (B, C, T) -> (B*T, C, 1)
		# Each time point becomes a separate batch, channels become sequence length
		x_reshaped = x.permute(0, 2, 1)  # (B, T, C)
		x_reshaped = x_reshaped.contiguous().view(B * T, C, 1)  # (B*T, C, 1)
		
		# Project to hidden_dim: (B*T, C, 1) -> (B*T, hidden_dim, C)
		h = self.channel_proj(x_reshaped)  # (B*T, hidden_dim, C)
		h = h.permute(0, 2, 1)  # (B*T, C, hidden_dim)
		# Apply BN correctly: (B*T, C, hidden_dim) -> (B*T, hidden_dim, C) -> BN -> (B*T, hidden_dim, C) -> (B*T, C, hidden_dim)
		h = self.bn(h.permute(0, 2, 1)).permute(0, 2, 1)  # (B*T, C, hidden_dim)
		h = self.relu(h)
		
		# Apply attention across channels (sequence length = C)
		attn_out, _ = self.mha(h, h, h)  # (B*T, C, hidden_dim)
		
		# Residual connection and layer norm
		attn_out = self.layernorm(h + attn_out)  # (B*T, C, hidden_dim)
		
		# Feed-forward network
		ffn_out = self.ffn(attn_out)  # (B*T, C, hidden_dim)
		attn_out = self.ffn_layernorm(attn_out + ffn_out)  # (B*T, C, hidden_dim)
		
		# Aggregate channel information (mean pooling across channels)
		channel_agg = attn_out.mean(dim=1)  # (B*T, hidden_dim)
		
		# Reshape back: (B*T, hidden_dim) -> (B, T, hidden_dim) -> (B, hidden_dim, T)
		h_out = channel_agg.view(B, T, self.hidden_dim)  # (B, T, hidden_dim)
		h_out = h_out.permute(0, 2, 1)  # (B, hidden_dim, T)
		
		# Return batch output: (B, hidden_dim, T)
		return h_out


class FrequencyBranch(nn.Module):
	"""FrequencyBranch expects input (B, C, T) and outputs (B, hidden_dim, T).

	Uses 1D convolution for frequency domain processing.
	"""
	def __init__(self, in_channels:int, hidden_dim:int=64, n_layers:int=3, channels_schedule:Optional[list]=None):
		super().__init__()
		# allow user to pass an explicit channel schedule for readability; otherwise build a simple schedule
		if channels_schedule is None:
			# simple doubling until hidden_dim then stay at hidden_dim
			channels_schedule = []
			cur = in_channels
			for i in range(n_layers):
				if i < n_layers - 1:
					cur = min(cur * 2, hidden_dim * 2)
				else:
					cur = hidden_dim
				channels_schedule.append(cur)

		layers = []
		cur_ch = in_channels
		for i in range(n_layers):
			out_ch = channels_schedule[i]
			layers.append(nn.Conv1d(cur_ch, out_ch, kernel_size=3, padding=1))
			layers.append(nn.BatchNorm1d(out_ch))
			layers.append(nn.ReLU(inplace=True))
			layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
			cur_ch = out_ch
		self.encoder = nn.Sequential(*layers)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: (B, C, T) - Batch of EEG frequency data (1D)
		result = self.encoder(x)
		return result  # (B, hidden_dim, T_out)


class MultiBranchExtractor(nn.Module):
    """Combines the three branches and exposes a simple forward interface.

    Args:
        c_channels: number of EEG channels (input C)
        hidden_dim: base feature dim for branches
        config: configuration dictionary
    """
    def __init__(self, c_channels:int=64, hidden_dim:int=64, config:dict=None):
        super().__init__()
        
        # Load config with defaults
        if config is None:
            config = {}
        
        model_config = config.get('model', {})
        time_branch_config = model_config.get('time_branch', {})
        channel_branch_config = model_config.get('channel_branch', {})
        freq_branch_config = model_config.get('frequency_branch', {})
        
        # Extract parameters with defaults
        time_n_layers = time_branch_config.get('n_layers', 2)
        time_n_heads = time_branch_config.get('n_heads', 4)
        channel_n_heads = channel_branch_config.get('n_heads', 4)
        freq_n_layers = freq_branch_config.get('n_layers', 3)
        
        self.time_branch = TimeBranch(in_channels=c_channels, hidden_dim=hidden_dim, 
                                    n_layers=time_n_layers, n_heads=time_n_heads)
        self.chan_branch = ChannelBranch(in_channels=c_channels, hidden_dim=hidden_dim, 
                                       n_heads=channel_n_heads)
        # frequency branch expects channel dimension as input channels; if frequency_map returns (B, C, F, T)
        self.freq_branch = FrequencyBranch(in_channels=c_channels, hidden_dim=hidden_dim, 
                                         n_layers=freq_n_layers)

    def forward(self, 
                chan_in: torch.Tensor,  # (B, C, 500)
                time_in: torch.Tensor,  # (B, C, 250)
                freq_in: torch.Tensor   # (B, C, 500) - 1D frequency data
                ) -> Dict[str, torch.Tensor]:
        chan_feat = self.chan_branch(chan_in)  # (B, hidden_dim, T)
        time_feat = self.time_branch(time_in)   # (B, hidden_dim, T)
        freq_feat = self.freq_branch(freq_in)   # (B, hidden_dim, T_out)

        return {
            'chan': chan_feat,
            'time': time_feat,
            'freq': freq_feat
        }


if __name__ == '__main__':
	# quick smoke test
	C = 64
	
	# Test fixed dimensions (no batch)
	chan = torch.randn(C, 500)      # (C, T)
	time = torch.randn(C, 250)      # (C, T)
	freq = torch.randn(C, 32, 16)   # (C, F, T)
	
	m = MultiBranchExtractor(c_channels=C, hidden_dim=64)
	out = m(chan, time, freq)
	for k, v in out.items():
		print(f"{k}: {v.shape}")  # Test output


