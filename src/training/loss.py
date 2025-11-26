"""
Custom loss functions including HRF-guided loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g.unsqueeze(1) @ g.unsqueeze(0)
    return window_2d


def _ssim_2d(x: torch.Tensor, y: torch.Tensor, window_size: int = 11, sigma: float = 1.5,
             data_range: float = 1.0, size_average: bool = True) -> torch.Tensor:
    """
    Compute SSIM for 4D tensors [B, C, H, W]. Assumes inputs are roughly in [0, data_range].
    """
    if x.ndim != 4 or y.ndim != 4:
        raise ValueError("SSIM expects inputs of shape [B, C, H, W]")
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")

    B, C, H, W = x.shape
    device, dtype = x.device, x.dtype

    window = _gaussian_window(window_size, sigma, device, dtype)
    window = window.expand(C, 1, window_size, window_size)

    padding = window_size // 2
    conv = F.conv2d

    mu_x = conv(x, window, padding=padding, groups=C)
    mu_y = conv(y, window, padding=padding, groups=C)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = conv(x * x, window, padding=padding, groups=C) - mu_x2
    sigma_y2 = conv(y * y, window, padding=padding, groups=C) - mu_y2
    sigma_xy = conv(x * y, window, padding=padding, groups=C) - mu_xy

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2))

    if size_average:
        return ssim_map.mean()
    # per-image mean over C,H,W
    return ssim_map.flatten(1).mean(dim=1)


class BalancedSSIM_MSELoss(nn.Module):
    """
    L(y, y_hat) = lambda1 * (1 - SSIM(y, y_hat)) + lambda2 * MSE(y, y_hat)
    - lambda1 controls structural similarity term (default 0.5)
    - lambda2 controls pixel-wise MSE term (default 0.5)
    """

    def __init__(self, lambda1: float = 0.5, lambda2: float = 0.5,
                 window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0):
        super().__init__()
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        self.window_size = int(window_size)
        self.sigma = float(sigma)
        self.data_range = float(data_range)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        # Ensure shapes match and are 4D [B, C, H, W]
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Shape mismatch: {tuple(y_pred.shape)} vs {tuple(y_true.shape)}")
        if y_pred.ndim != 4:
            raise ValueError("Expected tensors with shape [B, C, H, W]")

        # Sanitize inputs to avoid NaNs/Infs propagating through clamp/SSIM
        y_pred = torch.nan_to_num(y_pred, nan=0.0, posinf=self.data_range if self.data_range is not None else 1e6, neginf=0.0)
        y_true = torch.nan_to_num(y_true, nan=0.0, posinf=self.data_range if self.data_range is not None else 1e6, neginf=0.0)

        # Optionally clamp to valid data range to stabilize SSIM
        if self.data_range is not None:
            # Clamp after sanitization; ensure we don't clamp to a degenerate range
            y_pred = y_pred.clamp(0.0, self.data_range)
            y_true = y_true.clamp(0.0, self.data_range)

        ssim_val = _ssim_2d(y_pred, y_true, window_size=self.window_size, sigma=self.sigma,
                            data_range=self.data_range, size_average=True)
        mse_val = F.mse_loss(y_pred, y_true)
        loss = self.lambda1 * (1.0 - ssim_val) + self.lambda2 * mse_val
        return loss


# Convenience functional API
def ssim_mse_loss(y_pred: torch.Tensor, y_true: torch.Tensor,
                  lambda1: float = 0.5, lambda2: float = 0.5,
                  window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0) -> torch.Tensor:
    return BalancedSSIM_MSELoss(lambda1, lambda2, window_size, sigma, data_range)(y_pred, y_true)
