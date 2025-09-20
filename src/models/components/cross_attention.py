"""
Channel-wise attention module for EEG channel embeddings.

Design summary:
- Input: x [B, C, T] (float32 or float16)
- Steps:
  1) Adaptive average pool time -> t_pool (default 64)
  2) Grouped 1D conv: per-channel conv mapping to emb_dim (implemented as Conv1d with groups=C)
     -> shape after conv: [B, C*emb_dim, t_pool]
     -> reshape -> [B, C, emb_dim, t_pool] -> mean over time -> [B, C, emb_dim]
  3) Apply MultiHeadAttention over the channel axis (sequence length = C),
     using nn.MultiheadAttention(batch_first=True) with tokens shape [B, C, emb_dim].
  4) Residual + LayerNorm + FFN block per token.
- Output: [B, C, emb_dim]

Memory safety:
- Default emb_dim=64, t_pool=64, n_heads=4 to keep the attention matrix small (C x C).
- If an OOM occurs during attention, we fallback to returning the pre-attention channel embedding
  (the pooled grouped-conv embedding), so the pipeline can continue.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import warnings

class ChannelAttention(nn.Module):
    def __init__(
        self,
        in_channels: int,
        time_len: int,
        emb_dim: int = 64,
        n_heads: int = 4,
        t_pool: int = 64,
        ffn_expansion: int = 4,
        dropout: float = 0.1,
    ):
        """
        Args:
            in_channels: number of EEG channels (C)
            time_len: original time length T (for doc only)
            emb_dim: embedding dimension per channel (d). Must be divisible by n_heads.
            n_heads: number of attention heads.
            t_pool: pooled time length used to compute per-channel embeddings (e.g., 64).
            ffn_expansion: expansion factor for FFN hidden dim (default 4).
            dropout: dropout for attention and FFN.
        """
        super().__init__()
        assert emb_dim % n_heads == 0, "emb_dim must be divisible by n_heads"
        self.C = in_channels
        self.T = time_len
        self.d = emb_dim
        self.n_heads = n_heads
        self.t_pool = t_pool
        self.dropout = dropout
        self.ffn_expansion = ffn_expansion

        # grouped per-channel conv: in C -> out C*d, groups=C
        # input to Conv1d should be (B, in_channels, t_pool) and out (B, C*d, t_pool)
        self.group_conv = nn.Conv1d(
            in_channels=self.C,
            out_channels=self.C * self.d,
            kernel_size=3,
            padding=1,
            groups=self.C,
            bias=True,
        )

        # small layernorm for per-channel embeddings (applied on last dim)
        self.post_ln = nn.LayerNorm(self.d)

        # multihead attention over channels (seq_len = C)
        self.mha = nn.MultiheadAttention(embed_dim=self.d, num_heads=self.n_heads, batch_first=True, dropout=self.dropout)

        # LayerNorm and FFN for post-attention
        self.layernorm1 = nn.LayerNorm(self.d)
        self.ffn = nn.Sequential(
            nn.Linear(self.d, self.d * self.ffn_expansion),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout),
            nn.Linear(self.d * self.ffn_expansion, self.d),
            nn.Dropout(self.dropout),
        )
        self.layernorm2 = nn.LayerNorm(self.d)

        # small gating projection (optional) to allow downstream fusion to scale channel embeddings
        self.gate = nn.Sequential(
            nn.Linear(self.d, self.d),
            nn.Sigmoid()
        )

    def _safe_device_dtype(self, x: torch.Tensor):
        """Return device/dtype pair for safe tensor creation."""
        return x.device, x.dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor [B, C, T] or [C, T] (will be expanded to batch dim)
        Returns:
            ch_emb_out: Tensor [B, C, d]
        """
        # support non-batch input [C,T]
        if x.ndim == 2:
            x = x.unsqueeze(0)  # [1, C, T]

        B, C, T = x.shape
        assert C == self.C, f"ChannelAttention expected in_channels={self.C}, got {C}"
        # 1) pool time to t_pool
        if T != self.t_pool:
            x_pool = F.adaptive_avg_pool1d(x, output_size=self.t_pool)  # [B, C, t_pool]
        else:
            x_pool = x

        device, dtype = self._safe_device_dtype(x_pool)

        # 2) grouped conv to get per-channel embeddings across time
        # group_conv expects input shape (B, in_channels, t_pool)
        try:
            conv_out = self.group_conv(x_pool)  # [B, C*d, t_pool]
        except Exception as e:
            # if group conv fails for unexpected shapes, raise helpful error
            raise RuntimeError(f"ChannelAttention group_conv failed: {e}")

        # reshape -> [B, C, d, t_pool]
        conv_out = conv_out.view(B, C, self.d, self.t_pool)

        # time-aggregate (mean)
        ch_emb = conv_out.mean(dim=-1)  # [B, C, d]
        # apply small LN
        ch_emb = self.post_ln(ch_emb)  # LayerNorm over last dim

        # 3) Multi-head attention over the channel sequence (seq_len = C)
        # MHA expects (B, seq_len, embed_dim) when batch_first=True
        # We'll attempt to run attention; if OOM happens, fallback below.
        try:
            attn_out, attn_weights = self.mha(ch_emb, ch_emb, ch_emb)  # [B, C, d]
            # residual + layernorm
            ch_emb2 = self.layernorm1(ch_emb + attn_out)
            # FFN
            ffn_out = self.ffn(ch_emb2)
            ch_emb3 = self.layernorm2(ch_emb2 + ffn_out)  # [B, C, d]
            # gating (scale)
            gate = self.gate(ch_emb3)  # [B, C, d]
            ch_emb_out = ch_emb3 * gate
            return ch_emb_out  # [B, C, d]
        except RuntimeError as e:
            # If CUDA OOM or memory error, gracefully fallback to pre-attention embedding
            if 'out of memory' in str(e).lower():
                warnings.warn("ChannelAttention: CUDA OOM during MHA, falling back to pre-attention channel embedding. "
                              "Consider lowering emb_dim or t_pool, or using mixed precision.")
                torch.cuda.empty_cache()
                # return pre-attention embedding (still useful)
                return ch_emb  # [B, C, d]
            else:
                # re-raise other exceptions
                raise

    def extra_repr(self):
        return f"in_channels={self.C}, emb_dim={self.d}, n_heads={self.n_heads}, t_pool={self.t_pool}"


class ConvFusion(nn.Module):
    """
    Lightweight 1D convolutional fusion over time for concatenated branch features.

    Input expects a dict with keys 'chan', 'time', 'freq' where:
    - chan: (B, Dc, T1)
    - time: (B, Dt, T2)
    - freq: (B, Df, F, Tf) -> we spatially pool to (B, Df, Tf)

    The module aligns time to the max length among available branches via
    adaptive pooling, concatenates along channels, and applies depthwise-separable
    1D convolutions with SE gating. Output is a 2D map (B, D_out, H, W) by
    reshaping T back to HxW (expects T==H*W, default 64*64=4096).
    """
    def __init__(self, out_hw: int = 64, in_dim_sum: Optional[int] = None, mid_dim: int = 128, out_dim: int = 64):
        super().__init__()
        self.out_hw = out_hw
        self.mid_dim = mid_dim
        self.out_dim = out_dim
        # depthwise separable stack
        self.dw1 = nn.Conv1d(mid_dim, mid_dim, kernel_size=3, padding=1, groups=mid_dim)
        self.pw1 = nn.Conv1d(mid_dim, mid_dim, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(mid_dim)
        self.dw2 = nn.Conv1d(mid_dim, mid_dim, kernel_size=3, padding=1, groups=mid_dim)
        self.pw2 = nn.Conv1d(mid_dim, out_dim, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.act = nn.ReLU(inplace=True)
        # squeeze-excitation
        self.se_fc1 = nn.Linear(out_dim, max(8, out_dim // 8))
        self.se_fc2 = nn.Linear(max(8, out_dim // 8), out_dim)

        # initial reduce after concat (set dynamically once we know input dim)
        self.reduce = None

    def _align_1d(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        if x.size(-1) == target_len:
            return x
        return F.adaptive_avg_pool1d(x, target_len)

    def _ensure_reduce(self, in_dim: int):
        if self.reduce is None:
            self.reduce = nn.Conv1d(in_dim, self.mid_dim, kernel_size=1)

    def forward(self, feats: dict) -> torch.Tensor:
        chan = feats.get('chan', None)
        time = feats.get('time', None)
        freq = feats.get('freq', None)
        parts = []
        lens = []
        if chan is not None:
            parts.append(chan)
            lens.append(chan.size(-1))
        if time is not None:
            parts.append(time)
            lens.append(time.size(-1))
        if freq is not None:
            # pool freq over frequency bins -> (B, Df, Tf)
            if freq.ndim != 4:
                raise ValueError(f"freq feature must be 4D, got {tuple(freq.shape)}")
            freq_p = freq.mean(dim=2)
            parts.append(freq_p)
            lens.append(freq_p.size(-1))
        if not parts:
            raise ValueError("ConvFusion expects at least one feature input")

        target_len = max(lens)
        aligned = [self._align_1d(p, target_len) for p in parts]
        x = torch.cat(aligned, dim=1)
        self._ensure_reduce(x.size(1))
        x = self.reduce(x)

        # depthwise separable conv stack
        x = self.dw1(x)
        x = self.pw1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.dw2(x)
        x = self.pw2(x)
        x = self.bn2(x)
        x = self.act(x)

        # SE gating
        # global avg pool over time -> (B, C)
        gap = x.mean(dim=-1)
        w = torch.sigmoid(self.se_fc2(self.act(self.se_fc1(gap))))
        x = x * w.unsqueeze(-1)

        # reshape to (B, out_dim, H, W)
        T = x.size(-1)
        HW = self.out_hw * self.out_hw
        if T != HW:
            # adaptively pool to HW then reshape
            x = F.adaptive_avg_pool1d(x, HW)
        x2d = x.view(x.size(0), self.out_dim, self.out_hw, self.out_hw)
        return x2d