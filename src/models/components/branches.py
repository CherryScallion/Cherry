"""
CNN and self-attention branches for EEG and fMRI processing.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class TimeBranch(nn.Module):
	"""TimeBranch processes inputs shaped (B, C, T=250).

	Pipeline:
	- 1D conv layers over time per channel
	- channel-wise projection to hidden_dim
	- positional encoding + TransformerEncoder for long-range modeling
	Output shape: (B, hidden_dim, T_out) where T_out == T (by default)
	"""
	def __init__(self, in_channels:int, hidden_dim:int=64, n_layers:int=2, n_heads:int=4, dropout:float=0.1):
		super().__init__()
		self.in_channels = in_channels
		self.hidden_dim = hidden_dim

		# ensure transformer head divisibility
		assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"

		# initial conv to mix channel information into temporal filters
		self.conv1 = nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1)
		self.bn1 = nn.BatchNorm1d(hidden_dim)
		self.relu = nn.ReLU(inplace=True)

		# project to transformer dimension
		self.proj = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)

		# transformer encoder
		encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim*4, dropout=dropout, activation='relu')
		self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

		# positional encoding buffer (sinusoidal)
		self.register_buffer('pos_emb', self._build_sinusoidal_pos_emb(max_len=2048, d=hidden_dim))


	def _build_sinusoidal_pos_emb(self, max_len, d):
		pe = torch.zeros(max_len, d)
		position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
		div_term = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
		pe[:, 0::2] = torch.sin(position * div_term)
		pe[:, 1::2] = torch.cos(position * div_term)
		# shape (max_len, d)
		return pe

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: (B, C, T)
		if x.ndim != 3:
			raise ValueError(f"TimeBranch expected input with 3 dims (B,C,T), got {tuple(x.shape)}")

		B, C, T = x.shape
		# apply conv across time (treat channels as input channels)
		h = self.conv1(x)  # (B, hidden_dim, T)
		h = self.bn1(h)
		h = self.relu(h)
		h = self.proj(h)

		# prepare for transformer: (T, B, hidden_dim)
		h_t = h.permute(2, 0, 1)
		# add positional encoding along T
		pos = self.pos_emb[:T].unsqueeze(1)  # (T,1,hidden_dim)
		h_t = h_t + pos.to(h_t.dtype)
		h_out = self.transformer(h_t)  # (T, B, hidden_dim)
		h_out = h_out.permute(1, 2, 0)  # (B, hidden_dim, T)
		return h_out


class ChannelBranch(nn.Module):
	"""ChannelBranch processes inputs shaped (B, C, T=500).

	Strategy:
	- apply per-timepoint linear projection across channels (like multi-head attention across channels)
	- optionally apply temporal conv to keep time resolution
	Output: (B, hidden_dim, T)
	"""
	def __init__(self, in_channels:int, hidden_dim:int=64, n_heads:int=4, dropout:float=0.1):
		super().__init__()
		self.in_channels = in_channels
		self.hidden_dim = hidden_dim

		# Project channels -> hidden_dim per time step using 1x1 conv
		self.channel_proj = nn.Conv1d(in_channels, hidden_dim, kernel_size=1)
		self.bn = nn.BatchNorm1d(hidden_dim)
		self.relu = nn.ReLU()

		# optional temporal smoothing
		self.temp_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
		self.temp_bn = nn.BatchNorm1d(hidden_dim)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x shape: (B, C, T)
		if x.ndim != 3:
			raise ValueError(f"ChannelBranch expected input with 3 dims (B,C,T), got {tuple(x.shape)}")
		h = self.channel_proj(x)  # (B, hidden_dim, T)
		h = self.bn(h)
		h = self.relu(h)
		h = self.temp_conv(h)
		h = self.temp_bn(h)
		h = self.relu(h)
		return h


class FrequencyBranch(nn.Module):
	"""FrequencyBranch expects input (B, C, F, T) and outputs (B, hidden_dim, F_out, T_out).

	Uses a small 2D conv encoder stack.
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
			layers.append(nn.Conv2d(cur_ch, out_ch, kernel_size=3, padding=1))
			layers.append(nn.BatchNorm2d(out_ch))
			layers.append(nn.ReLU(inplace=True))
			layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
			cur_ch = out_ch
		self.encoder = nn.Sequential(*layers)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: (B, C, F, T)
		if x.ndim != 4:
			raise ValueError(f"FrequencyBranch expected input with 4 dims (B,C,F,T), got {tuple(x.shape)}")
		return self.encoder(x)


class MultiBranchExtractor(nn.Module):
    """Combines the three branches and exposes a simple forward interface.

    Args:
        c_channels: number of EEG channels (input C)
        hidden_dim: base feature dim for branches
    """
    def __init__(self, c_channels:int=64, hidden_dim:int=64):
        super().__init__()
        self.time_branch = TimeBranch(in_channels=c_channels, hidden_dim=hidden_dim)
        self.chan_branch = ChannelBranch(in_channels=c_channels, hidden_dim=hidden_dim)
        # frequency branch expects channel dimension as input channels; if frequency_map returns (B, C, F, T)
        self.freq_branch = FrequencyBranch(in_channels=c_channels, hidden_dim=hidden_dim)

    def forward(self, 
                chan_in: torch.Tensor,  # (B, C, 500)
                time_in: torch.Tensor,  # (B, C, 250)
                freq_in: torch.Tensor    # (B, C, F, T)
                ) -> Dict[str, torch.Tensor]:
        # shape checks
        if chan_in.ndim != 3:
            raise ValueError(f"chan_in expected (B,C,T), got {tuple(chan_in.shape)}")
        if time_in.ndim != 3:
            raise ValueError(f"time_in expected (B,C,T), got {tuple(time_in.shape)}")
        if freq_in.ndim != 4:
            raise ValueError(f"freq_in expected (B,C,F,T), got {tuple(freq_in.shape)}")

        chan_feat = self.chan_branch(chan_in)
        time_feat = self.time_branch(time_in)
        freq_feat = self.freq_branch(freq_in)

        return {
            'chan': chan_feat,
            'time': time_feat,
            'freq': freq_feat
        }


if __name__ == '__main__':
	# quick smoke test
	B = 2
	C = 64
	chan = torch.randn(B, C, 500)
	time = torch.randn(B, C, 250)
	freq = torch.randn(B, C, 32, 16)
	m = MultiBranchExtractor(c_channels=C, hidden_dim=64)
	out = m(chan, time, freq)
	for k, v in out.items():
		print(k, v.shape)


