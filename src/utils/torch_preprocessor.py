import torch
import torch.nn as nn
import torch.nn.functional as F


class TorchEEGPreprocessor(nn.Module):
    """
    GPU-accelerated EEG Preprocessor.
    Ensures numerical stability for mixed precision training.
    """
    def __init__(self, config):
        super().__init__()
        model_config = config.get('model', {})
        eeg_prep = model_config.get('eeg_preprocessing', {})
        
        self.target_len = eeg_prep.get('target_t_samples', 500)
        self.target_sfreq = eeg_prep.get('target_sfreq', 250)
        self.time_branch_samples = eeg_prep.get('time_branch_samples', 250)
        
        # STFT Parameters
        win_ms = eeg_prep.get('stft_window_ms', 128)
        hop_ms = eeg_prep.get('stft_hop_ms', 32)
        self.n_fft = int(win_ms * self.target_sfreq / 1000) 
        self.hop_length = int(hop_ms * self.target_sfreq / 1000) 
        self.win_length = self.n_fft
        
        self.register_buffer('window', torch.hann_window(self.win_length))
        self.spec_size = (32, 16) 

    @torch.no_grad()
    def forward(self, eeg_raw):
        """
        Input: [B, C, T_orig] Raw EEG
        Output: time_x, chan_x, freq_x, freq_map
        """
        # 1. Final Safety Net (即使 slice.py 洗过，这里再洗一次开销很小)
        eeg_raw = torch.nan_to_num(eeg_raw, nan=0.0, posinf=20.0, neginf=-20.0)
        eeg_raw = torch.clamp(eeg_raw, -20.0, 20.0)

        B, C, T = eeg_raw.shape
        
        # 2. Standardize Length to 500
        if T != self.target_len:
            chan_x = F.interpolate(eeg_raw, size=self.target_len, mode='linear', align_corners=False)
        else:
            chan_x = eeg_raw.clone()
            
        # 3. Time Branch Input (250)
        if self.target_len != self.time_branch_samples:
            time_x = F.interpolate(chan_x, size=self.time_branch_samples, mode='linear', align_corners=False)
        else:
            time_x = chan_x.clone()
            
        # 4. Frequency Branch Input (1D)
        freq_x = chan_x.clone()
        
        # 5. Frequency Map (STFT) - The Danger Zone
        flat_x = chan_x.view(-1, self.target_len) # [B*C, T]
        
        stft = torch.stft(
            flat_x, 
            n_fft=self.n_fft, 
            hop_length=self.hop_length, 
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
            center=True,
            pad_mode='reflect'
        )
        
        # [CRITICAL FIX] Numerical Stability
        spec = torch.abs(stft)
        # 必须加 clamp 防止 log(0) -> -inf
        spec = torch.clamp(spec, min=1e-5) 
        spec = torch.log10(spec)
        # 限制 log 后的范围，防止极值
        spec = torch.clamp(spec, min=-10.0, max=10.0)
        
        # Resize
        spec = spec.unsqueeze(1) # [B*C, 1, F, T]
        spec = F.interpolate(spec, size=self.spec_size, mode='bilinear', align_corners=False)
        freq_map = spec.view(B, C, self.spec_size[0], self.spec_size[1])
        
        return time_x, chan_x, freq_x, freq_map

