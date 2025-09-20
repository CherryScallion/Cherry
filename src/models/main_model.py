"""
Main model architecture integrating all components for EEG-fMRI fusion.
"""

import torch
import torch.nn as nn
from .components import branches, cross_attention, unet
from .eeg_preprocessor import branch_chan, branch_time, branch_freq, frequency_map
from .channel_compressor import ChannelCompressorLite
import numpy as np


def example_preprocess_five(npz_paths: list):
	"""Demonstration helper: caller should load 5 .npz files and pass paths here.

	Returns dict with preprocessor outputs for wiring into model branches.
	"""
	assert len(npz_paths) == 5
	slices = []
	for p in npz_paths:
		d = np.load(p, allow_pickle=True)
		data = d['eeg'] if 'eeg' in d else d['data']
		sf = int(d['sfreq']) if 'sfreq' in d else 250
		chs = d['ch_names'].tolist() if 'ch_names' in d else None
		slices.append((data, sf, chs))

	# branch_chan per-slice outputs are (channels, 500)
	chan_outs = [branch_chan(s[0], s[1]) for s in slices]
	# branch_time expects list of tuples (array, sfreq, ch_names)
	time_out = branch_time(slices)
	# branch_freq per-slice
	freq_outs = [branch_freq(s[0], s[1]) for s in slices]
	# frequency_map for first slice (example)
	fmap = frequency_map(slices[0][0], slices[0][1])

	# batchify helper: stack per-slice tensors into a batch dim
	import torch as _torch

	def _batchify_chan_list(chan_list):
		# chan_list: list of (C,500) numpy or torch tensors -> (B, C, 500)
		tensors = []
		for t in chan_list:
			if isinstance(t, _torch.Tensor):
				tt = t
			else:
				tt = _torch.as_tensor(t)
			if tt.ndim == 2:
				tensors.append(tt.unsqueeze(0))
			elif tt.ndim == 3:
				tensors.append(tt)
			else:
				raise ValueError(f"unexpected tensor dim for chan_list element: {tt.shape}")
		return _torch.cat(tensors, dim=0).to(dtype=_torch.float32)

	# produce batched chan/time/freq for B=5
	chan_batched = _batchify_chan_list(chan_outs)
	# time_out is (C, 250) -> make into (B, C, 250) by repeating along batch dim if needed
	if isinstance(time_out, _torch.Tensor):
		time_t = time_out
	else:
		time_t = _torch.as_tensor(time_out)
	if time_t.ndim == 2:
		time_batched = time_t.unsqueeze(0).repeat(len(slices), 1, 1).to(dtype=_torch.float32)
	elif time_t.ndim == 3:
		time_batched = time_t.to(dtype=_torch.float32)
	else:
		raise ValueError(f"unexpected time_out shape: {time_t.shape}")

	# freq_outs: list of (C,500) -> batchify similarly
	freq_batched = _batchify_chan_list(freq_outs)

	return {
		'chan_per_slice_batched': chan_batched,  # (B=5, C, 500)
		'time_merged_batched': time_batched,    # (B=5, C, 250)
		'freq_per_slice_batched': freq_batched, # (B=5, C, 500)
		'frequency_map_example': fmap
	}
def _ensure_batch(t: torch.Tensor) -> torch.Tensor:
    """Ensure tensor has batch dim; expected input shapes: (C,T) or (B,C,T)."""
    if isinstance(t, list):
        # list of tensors -> stack
        return torch.stack([_ensure_batch(x).squeeze(0) if x.ndim==3 else x for x in t], dim=0)
    if t.ndim == 2:
        return t.unsqueeze(0)
    return t

def example_preprocess_five(npz_files):
    """
    npz_files: list of 5 file paths (or preloaded dicts). This function demonstrates:
    - loading five slices,
    - calling preprocessor,
    - batchifying outputs for branches.
    Returns dict with batched tensors ready for MultiBranchExtractor.
    """
    # For safety, support passing in already-loaded arrays or file paths.
    chan_list = []
    freq_3d_list = []  # for branch_freq (3D)
    freq_4d_list = []  # for frequency_map (4D)
    time_slices = []  # will collect tuples (arr,sfreq,chnames) for branch_time
    for fp in npz_files:
        # if fp is a dict-like already:
        if isinstance(fp, dict):
            npz = fp
        else:
            npz = __import__('numpy').load(fp, allow_pickle=True)

        # expecting keys 'eeg', 'sfreq', 'ch_names'
        eeg = npz.get('eeg') if isinstance(npz, dict) or hasattr(npz, 'get') else npz['eeg']
        sfreq = int(npz.get('sfreq', 250)) if (isinstance(npz, dict) or hasattr(npz, 'get')) else int(npz.get('sfreq', 250))
        ch_names = npz.get('ch_names', [f"CH{i}" for i in range(eeg.shape[0])]) if (isinstance(npz, dict) or hasattr(npz, 'get')) else npz.get('ch_names', [f"CH{i}" for i in range(eeg.shape[0])])

        # call preprocessors
        ch_t = branch_chan(eeg, orig_sfreq=sfreq)           # [C,500]
        f_t = branch_freq(eeg, orig_sfreq=sfreq)           # [C,500] - 3D
        f_4d = frequency_map(eeg, orig_sfreq=sfreq)         # [C, F, T] - 4D for FrequencyBranch
        chan_list.append(ch_t)
        freq_3d_list.append(f_t)
        freq_4d_list.append(f_4d)
        time_slices.append((eeg, sfreq, ch_names))

    # batchify: stack per-slice tensors -> shape [B=5, C, 500]
    chan_batch = torch.stack([t for t in chan_list], dim=0)  # [B, C, 500]
    freq_3d_batch = torch.stack([t for t in freq_3d_list], dim=0)  # [B, C, 500]
    freq_4d_batch = torch.stack([t for t in freq_4d_list], dim=0)  # [B, C, F, T]

    # branch_time expects list of 5 tuples; we treat the 5 slices as one example for demo
    # branch_time returns [C,250] (per your preprocessor) -> we convert to batch [B=1, C, 250]
    time_tensor = branch_time(time_slices)  # returns [C,250]
    time_batch = time_tensor.unsqueeze(0)  # [1, C, 250]
    # If you want time branch to be B=5 aligning with others, you may call branch_time per-run differently.

    return {
        "chan_batch": chan_batch,     # [B, C, 500]
        "freq_3d_batch": freq_3d_batch,  # [B, C, 500] - for ConvFusion
        "freq_4d_batch": freq_4d_batch,  # [B, C, F, T] - for FrequencyBranch
        "time_batch": time_batch      # [1, C, 250]
    }

class MultiBranchExtractor(nn.Module):
    """
    Wrap the three branches and expose a forward returning dict for fusion.
    """
    def __init__(self, c_chan: int, hidden_dim: int = 64):
        super().__init__()
        self.time_branch = branches.TimeBranch(in_channels=c_chan, hidden_dim=hidden_dim)
        self.chan_branch = branches.ChannelBranch(in_channels=c_chan, hidden_dim=hidden_dim)
        self.freq_branch = branches.FrequencyBranch(in_channels=c_chan, hidden_dim=hidden_dim)

    def forward(self, time_x: torch.Tensor, chan_x: torch.Tensor, freq_x: torch.Tensor) -> dict:
        return {
            'time': self.time_branch(time_x),    # (B, hidden, T)
            'chan': self.chan_branch(chan_x),    # (B, hidden, T)
            'freq': self.freq_branch(freq_x),    # (B, hidden, F, T)
        }


class CherryFusionNet(nn.Module):
    """
    Top-level model: branches -> ConvFusion -> ChannelCompressor -> UNet decoder to fMRI.
    """
    def __init__(self, c_channels: int = 64, hidden_dim: int = 64, fmri_channels: int = 30, 
                 use_channel_compressor: bool = True, compressor_target_shape: tuple = (128, 8, 8)):
        super().__init__()
        self.c_channels = c_channels  # Store c_channels for later use
        self.hidden_dim = hidden_dim
        
        self.extractor = MultiBranchExtractor(c_chan=c_channels, hidden_dim=hidden_dim)
        self.fusion = cross_attention.ConvFusion(out_hw=64, mid_dim=hidden_dim * 2, out_dim=hidden_dim)
        
        # Channel attention for proper channel-wise embeddings
        self.channel_attention = cross_attention.ChannelAttention(
            in_channels=c_channels,
            time_len=500,  # chan_x has 500 time points
            emb_dim=hidden_dim,
            n_heads=4,
            t_pool=64
        )
        
        # Channel compressor for enhanced fusion
        self.use_channel_compressor = use_channel_compressor
        if use_channel_compressor:
            self.channel_compressor = ChannelCompressorLite(
                in_C=c_channels,
                in_d=hidden_dim,
                target_shape=compressor_target_shape,
                latent_dim=256
            )
            # Bottleneck fusion conv to combine UNet and compressor features
            C_u = compressor_target_shape[0]
            self.bottleneck_fuse_conv = nn.Conv2d(C_u * 2, C_u, kernel_size=1)
        
        # Use the compatible UNet pipeline
        self.decoder = unet.CompatibleUNetPipeline(
            fused_in_channels=hidden_dim, 
            fmri_out_channels=fmri_channels
        )

    def forward(self, time_x: torch.Tensor, chan_x: torch.Tensor, freq_x: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(time_x, chan_x, freq_x)
        fused_2d = self.fusion(feats)
        
        # Channel compressor integration
        if self.use_channel_compressor:
            # Get proper channel-wise embeddings using ChannelAttention
            # chan_x: [B, C, T] -> ChannelAttention -> [B, C, d]
            ch_emb = self.channel_attention(chan_x)  # [B, C, d]
            
            # Get compressed bottleneck features
            bottleneck_feat, aux_loss = self.channel_compressor(ch_emb)
            
            # Concatenate with UNet bottleneck (simplified: concatenate with fused_2d)
            # In a real implementation, this would be at the UNet bottleneck layer
            C_u = bottleneck_feat.size(1)
            H, W = bottleneck_feat.size(2), bottleneck_feat.size(3)
            
            # Resize fused_2d to match bottleneck_feat spatial dimensions
            fused_2d_resized = F.interpolate(fused_2d, size=(H, W), mode='bilinear', align_corners=False)
            
            # Concatenate along channel dimension
            fused_with_compressor = torch.cat([fused_2d_resized, bottleneck_feat], dim=1)
            fused_with_compressor = self.bottleneck_fuse_conv(fused_with_compressor)
            
            # Resize back to original size for UNet
            fused_2d = F.interpolate(fused_with_compressor, size=(64, 64), mode='bilinear', align_corners=False)
        
        out = self.decoder(fused_2d)
        return out


def smoke_forward():
    # generate dummy tensors with reasonable shapes
    B, C = 1, 64
    time_x = torch.randn(B, C, 250)
    chan_x = torch.randn(B, C, 500)
    freq_x = torch.randn(B, C, 32, 16)  # 4D for FrequencyBranch
    
    # Test with channel compressor enabled
    model = CherryFusionNet(
        c_channels=C, 
        hidden_dim=64, 
        fmri_channels=30,
        use_channel_compressor=True,
        compressor_target_shape=(128, 8, 8)
    )
    model.eval()
    with torch.no_grad():
        y = model(time_x, chan_x, freq_x)
    return y


if __name__ == "__main__":
    y = smoke_forward()
    print("Smoke output:", tuple(y.shape))