"""
Model training and evaluation logic.

Implements:
	- EEGfMRIDataset (loads EEG/fMRI, applies preprocessing)
	- train/val loops with BalancedSSIM_MSELoss
	- checkpointing best validation loss
	- main() with argparse
"""

import os
import sys
import math
import time
import json
import argparse
import logging
import yaml
from datetime import datetime
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from tqdm import tqdm
from torch.amp import GradScaler, autocast  # Mixed precision training
import h5py

# Use the new universal data loader
from ..utils.data_loader import prepare_training_data, prepare_inference_data
from ..utils.torch_preprocessor import TorchEEGPreprocessor

from ..models.main_model import CherryFusionNet
from .loss import BalancedSSIM_MSELoss


def load_config(config_path="configs/config.yaml"):
	"""Load configuration from YAML file."""
	# Get the directory where this script is located
	script_dir = os.path.dirname(os.path.abspath(__file__))
	# Go up to project root (src/training -> src -> project root)
	project_root = os.path.dirname(os.path.dirname(script_dir))
	# Construct absolute path to config file
	abs_config_path = os.path.join(project_root, config_path)

	try:
		with open(abs_config_path, 'r', encoding='utf-8') as f:
			config = yaml.safe_load(f)
		return config
	except FileNotFoundError:
		print(f"❌ Config file not found: {abs_config_path}")
		return None
	except yaml.YAMLError as e:
		print(f"❌ Error parsing config file: {e}")
		return None


# ------------------------- Logging --------------------------------
def setup_logger() -> logging.Logger:
	logger = logging.getLogger("trainer")
	if logger.handlers:
		return logger
	logger.setLevel(logging.INFO)
	ch = logging.StreamHandler(sys.stdout)
	ch.setLevel(logging.INFO)
	formatter = logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s')
	ch.setFormatter(formatter)
	logger.addHandler(ch)
	return logger


logger = setup_logger()


def generate_training_report(args, config, train_losses, val_losses, final_metrics, training_time, model_dir):
	"""
	Generate a comprehensive training report in the model directory.

	Args:
		args: Training arguments
		config: Configuration dictionary
		train_losses: List of training losses per epoch
		val_losses: List of validation losses per epoch
		final_metrics: Dictionary with final performance metrics
		training_time: Total training time in seconds
		model_dir: Directory where the model is saved
	"""
	# Create report file path - make sure it's relative to project root
	if not os.path.isabs(model_dir):
		# If model_dir is relative, make it relative to project root
		script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
		model_dir = os.path.join(script_dir, model_dir)

	timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
	report_path = os.path.join(model_dir, f"training_report_{timestamp}.txt")

	# Ensure model directory exists
	os.makedirs(model_dir, exist_ok=True)

	with open(report_path, 'w', encoding='utf-8') as f:
		# Header
		f.write("=" * 80 + "\n")
		f.write("CHERRY FUSION NET TRAINING REPORT\n")
		f.write("=" * 80 + "\n\n")

		# Training timestamp and duration
		f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
		f.write(f"Training Duration: {training_time:.2f} seconds ({training_time/3600:.2f} hours)\n\n")

		# Training configuration
		f.write("TRAINING CONFIGURATION\n")
		f.write("-" * 30 + "\n")
		f.write(f"Epochs: {args.epochs}\n")
		f.write(f"Batch Size: {args.batch_size}\n")
		f.write(f"Learning Rate: {args.lr}\n")
		f.write(f"Loss Weights: λ1={args.lambda1}, λ2={args.lambda2}\n")
		f.write(f"EEG Channels: {args.eeg_channels}\n")
		f.write(f"Hidden Dimension: {args.hidden_dim}\n")
		f.write(f"fMRI Channels: {args.fmri_channels}\n")
		f.write(f"Device: {args.device}\n")
		f.write(f"Num Workers: {args.num_workers}\n")
		f.write(f"Save Path: {args.save}\n\n")

		# Model configuration
		if config and 'model' in config:
			f.write("MODEL CONFIGURATION\n")
			f.write("-" * 30 + "\n")
			model_config = config['model']
			for key, value in model_config.items():
				f.write(f"{key}: {value}\n")
			f.write("\n")

		# Training data statistics
		f.write("DATA STATISTICS\n")
		f.write("-" * 30 + "\n")
		f.write(f"EEG List: {args.eeg_list or 'Default'}\n")
		f.write(f"fMRI List: {args.fmri_list or 'Default'}\n")
		f.write(f"Training Samples: {len(train_losses) if train_losses else 'N/A'}\n")
		f.write(f"Validation Samples: {len(val_losses) if val_losses else 'N/A'}\n\n")

		# Training performance
		f.write("TRAINING PERFORMANCE\n")
		f.write("-" * 30 + "\n")

		def _format_list(vals):
			return ", ".join([f"{v:.6f}" for v in vals])

		if train_losses:
			f.write("Training Loss per Epoch:\n")
			try:
				f.write(_format_list(train_losses) + "\n")
			except Exception:
				# fallback to repr
				f.write(repr(train_losses) + "\n")

			# Training loss statistics
			arr = np.array(train_losses, dtype=float)
			f.write("Training Loss Statistics:\n")
			f.write(f"  mean: {arr.mean():.6f}\n")
			f.write(f"  std:  {arr.std():.6f}\n")
			f.write(f"  min:  {arr.min():.6f}\n")
			f.write(f"  max:  {arr.max():.6f}\n")

		if val_losses:
			f.write("Validation Loss per Epoch:\n")
			try:
				f.write(_format_list(val_losses) + "\n")
			except Exception:
				f.write(repr(val_losses) + "\n")

			arrv = np.array(val_losses, dtype=float)
			f.write("Validation Loss Statistics:\n")
			f.write(f"  mean: {arrv.mean():.6f}\n")
			f.write(f"  std:  {arrv.std():.6f}\n")
			f.write(f"  min:  {arrv.min():.6f}\n")
			f.write(f"  max:  {arrv.max():.6f}\n")

		# Final performance metrics
		f.write("FINAL PERFORMANCE METRICS\n")
		f.write("-" * 30 + "\n")
		if final_metrics:
			for key, value in final_metrics.items():
				if isinstance(value, float):
					f.write(f"{key}: {value:.6f}\n")
				else:
					f.write(f"{key}: {value}\n")
		f.write("\n")

		# Training analysis
		f.write("TRAINING ANALYSIS\n")
		f.write("-" * 30 + "\n")

		if train_losses:
			# Check for convergence
			if len(train_losses) >= 3:
				recent_avg = float(np.mean(train_losses[-3:]))
				early_avg = float(np.mean(train_losses[:3]))
				improvement = early_avg - recent_avg
				f.write(f"Recent avg (last 3 epochs): {recent_avg:.6f}\n")
				f.write(f"Early avg (first 3 epochs):  {early_avg:.6f}\n")
				f.write(f"Improvement: {improvement:.6f}\n")
				if improvement < 0.001:
					f.write("WARNING: Training may not be converging properly\n")
				elif improvement > 0.1:
					f.write("GOOD: Training shows good convergence\n")
				else:
					f.write("INFO: Training is converging but slowly\n")
				f.write("\n")

			# Check for overfitting
			if val_losses and len(val_losses) == len(train_losses):
				train_final = float(train_losses[-1])
				val_final = float(val_losses[-1])
				gap = val_final - train_final
				f.write(f"Final train loss: {train_final:.6f}, final val loss: {val_final:.6f}, gap: {gap:.6f}\n")
				if gap > 0.5:
					f.write("WARNING: Possible overfitting detected\n")
				elif gap < -0.1:
					f.write("WARNING: Validation loss lower than training loss\n")
				else:
					f.write("GOOD: Training/validation gap looks reasonable\n")
				f.write("\n")

		# System information
		f.write("SYSTEM INFORMATION\n")
		f.write("-" * 30 + "\n")
		f.write(f"Python Version: {sys.version.split()[0]}\n")
		f.write(f"PyTorch Version: {torch.__version__}\n")

		if torch.cuda.is_available():
			f.write(f"CUDA Available: Yes\n")
			f.write(f"CUDA Version: {torch.version.cuda}\n")
			f.write(f"GPU Device: {torch.cuda.get_device_name()}\n")
			f.write(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB\n")
		else:
			f.write("CUDA Available: No\n")

		# Model information
		f.write("\nMODEL INFORMATION\n")
		f.write("-" * 30 + "\n")
		# We'll need to pass the model to get parameter count
		f.write("Model: CherryFusionNet\n")
		f.write(f"Configuration switches:\n")
		if config and 'model' in config:
			model_cfg = config['model']
			f.write(f"  - Use branches: {model_cfg.get('use_branches', True)}\n")
			f.write(f"  - Use branch attention: {model_cfg.get('use_branch_attention', True)}\n")
			f.write(f"  - Enable bottleneck injection: {model_cfg.get('enable_bottleneck_injection', True)}\n")

		# Recommendations
		f.write("\nRECOMMENDATIONS\n")
		f.write("-" * 30 + "\n")

		if train_losses and train_losses[-1] > 0.5:
			f.write("* Loss is still high. Consider:\n")
			f.write("  - Increasing training epochs\n")
			f.write("  - Adjusting learning rate\n")
			f.write("  - Checking data preprocessing\n")
			f.write("  - Enabling more model components\n")

		if val_losses and len(val_losses) >= 5:
			# Check if validation is improving
			recent_val = np.mean(val_losses[-3:])
			early_val = np.mean(val_losses[:3])
			if early_val - recent_val < 0.01:
				f.write("* Validation loss not improving significantly. Consider:\n")
				f.write("  - Data augmentation\n")
				f.write("  - Regularization techniques\n")
				f.write("  - Architecture modifications\n")

		if not final_metrics.get('ssim', 0) > 0.5:
			f.write("* SSIM is low. Consider:\n")
			f.write("  - Increasing SSIM weight in loss function\n")
			f.write("  - Better spatial feature learning\n")

		f.write("\n" + "=" * 80 + "\n")
		f.write("END OF REPORT\n")
		f.write("=" * 80 + "\n")

	print(f"SUCCESS: Training report generated: {report_path}")
	return report_path


# ------------------------- Dataset --------------------------------
class EEGfMRIDataset(Dataset):
	"""Dataset that pairs EEG npz/h5 files with fMRI arrays.

	Supports both:
	- NPZ format: individual slice files (.npz)
	- H5 format: subject-level files containing multiple slices (.h5)

	Assumptions:
	- eeg_list: list of npz/h5 file paths
	- fmri_list: list of npy/npz/h5 paths aligned with eeg_list
	- For H5 files: each file contains 'eeg_raw' [N,C,T] and 'fmri_norm' [N,O,H,W]
	- For NPZ files: each file contains 'eeg' [C,T] or 'data' [C,T]
	- Outputs:
		eeg_raw: [C, T] - Raw EEG data for GPU preprocessing
		fmri_y: [O, H, W] normalized to [0,1]
	"""

	def __init__(self, eeg_list: List[str], fmri_list: Optional[List[str]] = None, data_dir: Optional[str] = None):
		super().__init__()
		self.eeg_list = list(eeg_list)
		self.fmri_list = list(fmri_list) if fmri_list is not None else []
		
		# Build index mapping for H5 files (file_idx -> (h5_path, slice_idx))
		# For NPZ files: file_idx -> (npz_path, 0)
		self.index_map: List[Tuple[str, int, str]] = []  # (eeg_path, slice_idx, fmri_path)
		
		for eeg_path in self.eeg_list:
			if eeg_path.endswith('.h5'):
				# H5 file: need to load all slices
				# For H5 files, fMRI is usually in the same file
				fmri_path = None  # Will try to load from same file

				# Open file temporarily to get slice count - use context manager
				try:
					with h5py.File(eeg_path, 'r') as h5_file:
						if 'eeg_raw' in h5_file:
							num_slices = h5_file['eeg_raw'].shape[0]
							logger.debug(f"H5 file {eeg_path} contains {num_slices} slices")
							# Add all slices from this H5 file
							for slice_idx in range(num_slices):
								self.index_map.append((eeg_path, slice_idx, fmri_path))
						else:
							# H5 file without slices, treat as single slice
							logger.warning(f"H5 file {eeg_path} missing 'eeg_raw' dataset, treating as single slice")
							self.index_map.append((eeg_path, 0, None))
				except Exception as e:
					logger.error(f"Failed to index H5 file {eeg_path}: {e}, skipping")
					import traceback
					logger.error(traceback.format_exc())
			else:
				# NPZ file: single slice
				fmri_path = None
				if len(self.fmri_list) > len(self.index_map):
					fmri_path = self.fmri_list[len(self.index_map)] if len(self.fmri_list) > len(self.index_map) else None
				self.index_map.append((eeg_path, 0, fmri_path))
		
		logger.info(f"Dataset initialized with {len(self.index_map)} slices from {len(self.eeg_list)} files")

	def __len__(self) -> int:
		return len(self.index_map)

	def _load_eeg(self, path: str) -> Tuple[np.ndarray, int, List[str]]:
		# Handle dummy paths for testing
		if path.startswith('dummy_eeg_'):
			# Generate random EEG data for testing
			eeg = np.random.randn(64, 1000).astype(np.float32)  # 64 channels, 1000 time points
			sfreq = 250
			ch_names = [f"CH{i}" for i in range(64)]
			return eeg, sfreq, ch_names
		
		d = np.load(path, allow_pickle=True)
		eeg = d['eeg'] if 'eeg' in d else d['data']
		sfreq = int(d['sfreq']) if 'sfreq' in d else 250
		ch_names = d['ch_names'].tolist() if 'ch_names' in d else [f"CH{i}" for i in range(eeg.shape[0])]
		return eeg, sfreq, ch_names

	def _load_fmri(self, idx: int) -> torch.Tensor:
		if idx < len(self.fmri_list):
			path = self.fmri_list[idx]
			if path.endswith('.npy'):
				arr = np.load(path)
			elif path.endswith('.npz'):
				dd = np.load(path)
				# try common keys; else take first array
				if 'fmri' in dd:
					arr = dd['fmri']
				else:
					key = list(dd.files)[0]
					arr = dd[key]
			else:
				# unsupported → dummy
				arr = np.random.rand(30, 64, 64).astype('float32')
		else:
			arr = np.random.rand(30, 64, 64).astype('float32')

		t = torch.as_tensor(arr, dtype=torch.float32)
		# min-max to [0,1] per-sample (avoid div by zero)
		min_v = t.amin(dim=(-2, -1), keepdim=True)
		max_v = t.amax(dim=(-2, -1), keepdim=True)
		t = (t - min_v) / (max_v - min_v + 1e-6)
		return t

	def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
		# Get file path and slice index from index map
		eeg_path, slice_idx, fmri_path = self.index_map[idx]
		
		# 1. Load Raw EEG - Support both H5 and NPZ formats
		try:
			if eeg_path.endswith('.h5'):
				# Load from H5 file - use context manager to ensure file is closed
				# DO NOT use h5_file.close() manually with context manager, it's redundant
				with h5py.File(eeg_path, 'r') as h5_file:
					if 'eeg_raw' in h5_file:
						eeg_data = h5_file['eeg_raw']
						if len(eeg_data.shape) == 3:  # [N, C, T]
							raw_eeg = np.array(eeg_data[slice_idx], dtype=np.float32).copy()  # [C, T] - copy to avoid reference issues
						else:  # [C, T]
							raw_eeg = np.array(eeg_data, dtype=np.float32).copy()
					else:
						raise KeyError("H5 file missing 'eeg_raw' dataset")
			else:
				# Load from NPZ file
				d = np.load(eeg_path, allow_pickle=True)
				raw_eeg = d['data'] if 'data' in d else d['eeg']
				if not isinstance(raw_eeg, np.ndarray):
					raw_eeg = np.array(raw_eeg, dtype=np.float32)
				else:
					raw_eeg = raw_eeg.astype(np.float32)
		except Exception as e:
			logger.error(f"Failed to load EEG from {eeg_path} (slice {slice_idx}): {e}")
			import traceback
			logger.error(traceback.format_exc())
			raw_eeg = np.zeros((64, 500), dtype=np.float32)
		
		# 2. Load fMRI - Support both H5 and NPZ/NPY formats
		try:
			if fmri_path and os.path.exists(fmri_path) and fmri_path.endswith('.h5'):
				# Load from separate H5 file
				with h5py.File(fmri_path, 'r') as h5_file:
					if 'fmri_norm' in h5_file:
						fmri_data = h5_file['fmri_norm']
						if len(fmri_data.shape) == 4:  # [N, O, H, W]
							fmri_arr = np.array(fmri_data[slice_idx], dtype=np.float32).copy()  # [O, H, W] - copy to avoid reference issues
						else:  # [O, H, W]
							fmri_arr = np.array(fmri_data, dtype=np.float32).copy()
					else:
						raise KeyError("H5 file missing 'fmri_norm' dataset")
			elif eeg_path.endswith('.h5') and (not fmri_path or not os.path.exists(fmri_path)):
				# Try to load fMRI from same H5 file as EEG (most common case)
				with h5py.File(eeg_path, 'r') as h5_file:
					if 'fmri_norm' in h5_file:
						fmri_data = h5_file['fmri_norm']
						if len(fmri_data.shape) == 4:  # [N, O, H, W]
							fmri_arr = np.array(fmri_data[slice_idx], dtype=np.float32).copy()  # [O, H, W] - copy to avoid reference issues
						else:  # [O, H, W]
							fmri_arr = np.array(fmri_data, dtype=np.float32).copy()
					else:
						raise KeyError("H5 file missing 'fmri_norm' dataset")
			else:
				# Use existing NPZ/NPY loading logic
				fmri = self._load_fmri_from_npz(idx)
				return {
					'eeg_raw': torch.from_numpy(raw_eeg).float() if not isinstance(raw_eeg, torch.Tensor) else raw_eeg.float(),
					'fmri_y': fmri
				}
		except Exception as e:
			logger.error(f"Failed to load fMRI (slice {slice_idx}): {e}")
			import traceback
			logger.error(traceback.format_exc())
			fmri_arr = np.random.rand(30, 64, 64).astype('float32')
		
		# 3. Convert to Tensor
		eeg_tensor = torch.from_numpy(raw_eeg).float()  # [C, T]
		if eeg_tensor.ndim == 1:
			eeg_tensor = eeg_tensor.unsqueeze(0)
		
		fmri_tensor = torch.from_numpy(fmri_arr).float()  # [O, H, W]
		# Normalize fMRI to [0, 1] (H5 files may already be normalized, but do it anyway for consistency)
		min_v = fmri_tensor.amin(dim=(-2, -1), keepdim=True)
		max_v = fmri_tensor.amax(dim=(-2, -1), keepdim=True)
		fmri_tensor = (fmri_tensor - min_v) / (max_v - min_v + 1e-6)
		
		# Return raw data. The dimensions might be dynamic, GPU preprocessor handles standardization.
		return {
			'eeg_raw': eeg_tensor, 
			'fmri_y': fmri_tensor
		}
	
	def _load_fmri_from_npz(self, idx: int) -> torch.Tensor:
		"""Load fMRI from NPZ/NPY file (for backward compatibility)."""
		if idx < len(self.fmri_list):
			path = self.fmri_list[idx]
			if path.endswith('.npy'):
				arr = np.load(path)
			elif path.endswith('.npz'):
				dd = np.load(path)
				if 'fmri' in dd:
					arr = dd['fmri']
				else:
					key = list(dd.files)[0]
					arr = dd[key]
			else:
				arr = np.random.rand(30, 64, 64).astype('float32')
		else:
			arr = np.random.rand(30, 64, 64).astype('float32')
		
		t = torch.as_tensor(arr, dtype=torch.float32)
		min_v = t.amin(dim=(-2, -1), keepdim=True)
		max_v = t.amax(dim=(-2, -1), keepdim=True)
		t = (t - min_v) / (max_v - min_v + 1e-6)
		return t


# ------------------------- Train / Val Loops --------------------------------
def train_one_epoch(model: torch.nn.Module, loader: DataLoader, criterion: torch.nn.Module,
					 optimizer: optim.Optimizer, device: torch.device, preprocessor: TorchEEGPreprocessor, epoch: int = 0) -> float:
	model.train()
	total_loss = 0.0
	count = 0
	
	# Initialize mixed precision training scaler (let PyTorch choose device)
	scaler = GradScaler()
	
	# Gradient accumulation steps (simulate larger batch size)
	accumulation_steps = 4
	effective_batch_size = len(loader) * accumulation_steps
	
	# Create simplified progress bar with dynamic width for better readability
	pbar = tqdm(
		loader,
		desc=f"Epoch {epoch}",
		bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}',
		dynamic_ncols=True
	)
	
	for batch_idx, batch in enumerate(pbar):
		try:
			# Load batch data to device
			eeg_raw = batch['eeg_raw'].to(device)  # [B,C,T] - Raw EEG data
			fmri_y = batch['fmri_y'].to(device)    # [B,O,H,W] - Target fMRI data

			# Validate shapes before processing
			if eeg_raw.shape[0] != fmri_y.shape[0]:
				raise ValueError(f"Batch size mismatch: eeg_raw batch={eeg_raw.shape[0]}, fmri_y batch={fmri_y.shape[0]}")

			# GPU Preprocessing
			with torch.no_grad():
				time_x, chan_x, freq_x, freq_map = preprocessor(eeg_raw)

			# Diagnostic checks: ensure preprocessor outputs are finite
			for name, tensor in (('time_x', time_x), ('chan_x', chan_x), ('freq_x', freq_x), ('freq_map', freq_map)):
				if torch.isnan(tensor).any() or torch.isinf(tensor).any():
					logger.error(f"Non-finite values detected in preprocessor output '{name}' for batch {batch_idx}")
					logger.error(f"  {name} min: {tensor.min()}, max: {tensor.max()}, shape: {tensor.shape}")
					# Save diagnostics and continue to next batch to avoid crashing whole training
					dbg_path = os.path.join('checkpoints', f'preproc_nonfinite_epoch{epoch}_batch{batch_idx}.pt')
					os.makedirs(os.path.dirname(dbg_path), exist_ok=True)
					torch.save({
						'eeg_raw': eeg_raw.detach().cpu(),
						'name': name,
						'problem_tensor': tensor.detach().cpu()
					}, dbg_path)
					logger.info(f"Saved preprocessor debug tensors to {dbg_path}")
					# Skip this batch to continue training
					optimizer.zero_grad()
					continue
		except Exception as e:
			logger.error(f"Error in batch {batch_idx} data loading/preprocessing: {e}")
			import traceback
			logger.error(traceback.format_exc())
			if batch_idx == 0:
				# If first batch fails, log detailed info and raise
				logger.error("First batch failed - this indicates a data loading issue")
				logger.error(f"Batch keys: {list(batch.keys()) if 'batch' in locals() else 'N/A'}")
				if 'batch' in locals():
					for k, v in batch.items():
						if isinstance(v, torch.Tensor):
							logger.error(f"  {k}: shape={v.shape}, dtype={v.dtype}")
			raise  # Re-raise to stop training and debug

		# Forward pass with mixed precision training
		with autocast(device.type):
			pred = model(time_x, chan_x, freq_x, freq_map)

			# Debug: Check for nan/inf values in model output and targets
			if torch.isnan(pred).any() or torch.isinf(pred).any():
				logger.error("Model output contains nan/inf values!")
				logger.error(f"  pred min: {torch.nanmin(pred) if torch.isfinite(pred).any() else float('nan')}, max: {torch.nanmax(pred) if torch.isfinite(pred).any() else float('nan')}")
				logger.error(f"  pred shape: {pred.shape}")
				# Save diagnostics and skip this batch
				dbg_path = os.path.join('checkpoints', f'nonfinite_pred_epoch{epoch}_batch{batch_idx}.pt')
				os.makedirs(os.path.dirname(dbg_path), exist_ok=True)
				try:
					torch.save({
						'eeg_raw': eeg_raw.detach().cpu(),
						'time_x': time_x.detach().cpu(),
						'chan_x': chan_x.detach().cpu(),
						'freq_x': freq_x.detach().cpu(),
						'freq_map': freq_map.detach().cpu(),
						'fmri_y': fmri_y.detach().cpu(),
						'pred': pred.detach().cpu()
					}, dbg_path)
					logger.info(f"Saved non-finite prediction diagnostics to {dbg_path}")
				except Exception as e:
					logger.error(f"Failed to save diagnostics: {e}")
				optimizer.zero_grad()
				continue

			if torch.isnan(fmri_y).any() or torch.isinf(fmri_y).any():
				logger.error("Target contains nan/inf values!")
				logger.error(f"  fmri_y min: {fmri_y.min()}, max: {fmri_y.max()}")
				dbg_path = os.path.join('checkpoints', f'nonfinite_target_epoch{epoch}_batch{batch_idx}.pt')
				os.makedirs(os.path.dirname(dbg_path), exist_ok=True)
				try:
					torch.save({
						'eeg_raw': eeg_raw.detach().cpu(),
						'time_x': time_x.detach().cpu(),
						'chan_x': chan_x.detach().cpu(),
						'freq_x': freq_x.detach().cpu(),
						'freq_map': freq_map.detach().cpu(),
						'fmri_y': fmri_y.detach().cpu()
					}, dbg_path)
					logger.info(f"Saved non-finite target diagnostics to {dbg_path}")
				except Exception as e:
					logger.error(f"Failed to save diagnostics: {e}")
				optimizer.zero_grad()
				continue

			# [CRITICAL FIX] Force FP32 for Loss Calculation
			# Cast predictions and targets to float32 before computing loss to avoid mixed-precision overflow
			loss = criterion(pred.float(), fmri_y.float()) / accumulation_steps  # Scale loss for gradient accumulation

			if not torch.isfinite(loss):
				logger.error(f"Loss is not finite: {loss}")
				dbg_path = os.path.join('checkpoints', f'nonfinite_loss_epoch{epoch}_batch{batch_idx}.pt')
				os.makedirs(os.path.dirname(dbg_path), exist_ok=True)
				try:
					torch.save({
						'eeg_raw': eeg_raw.detach().cpu(),
						'time_x': time_x.detach().cpu(),
						'chan_x': chan_x.detach().cpu(),
						'freq_x': freq_x.detach().cpu(),
						'freq_map': freq_map.detach().cpu(),
						'fmri_y': fmri_y.detach().cpu(),
						'pred': pred.detach().cpu(),
						'loss': loss.detach().cpu() if isinstance(loss, torch.Tensor) else loss
					}, dbg_path)
					logger.info(f"Saved non-finite loss diagnostics to {dbg_path}")
				except Exception as e:
					logger.error(f"Failed to save diagnostics: {e}")
				optimizer.zero_grad()
				continue
		
		# Capture current batch loss (rescaled) before backward pass for logging
		batch_loss = loss.detach().item() * accumulation_steps
		
		# Backward pass with gradient scaling
		scaler.scale(loss).backward()
		
		# Gradient accumulation - update weights every accumulation_steps or at final batch
		should_step = ((batch_idx + 1) % accumulation_steps == 0) or ((batch_idx + 1) == len(loader))
		if should_step:
			# Gradient clipping to prevent exploding gradients
			scaler.unscale_(optimizer)
			torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
			
			scaler.step(optimizer)
			scaler.update()
			optimizer.zero_grad()
		
		# GPU memory monitoring (check every 10 batches)
		if device.type == 'cuda' and batch_idx % 10 == 0:
			allocated = torch.cuda.memory_allocated() / (1024**3)
			cached = torch.cuda.memory_reserved() / (1024**3)
			if allocated > 4.5:  # Warning if memory usage exceeds 4.5GB
				logger.warning(f"High GPU memory usage: {allocated:.2f} GB (cached: {cached:.2f} GB)")

		# Accumulate loss statistics
		bs = pred.size(0)
		total_loss += batch_loss * bs  # Restore original loss scale
		count += bs
		
		# Update progress bar with real-time loss information
		avg_loss = total_loss / max(count, 1)
		pbar.set_postfix({
			'BatchLoss': f'{batch_loss:.4f}',
			'AvgLoss': f'{avg_loss:.4f}'
		})

	return total_loss / max(count, 1)


def validate(model: torch.nn.Module, loader: DataLoader, criterion: torch.nn.Module,
			 device: torch.device, preprocessor: TorchEEGPreprocessor, epoch: int = 0) -> float:
	model.eval()
	total_loss = 0.0
	count = 0
	
	print(f"\nVALIDATION: Epoch {epoch} Validation Progress:")
	print("=" * 60)
	
	# Create progress bar for validation
	pbar = tqdm(loader, desc=f"Epoch {epoch} Validation", 
				bar_format='{l_bar}{bar:30}{r_bar}{bar:-30b}')
	
	with torch.no_grad():
		for batch_idx, batch in enumerate(pbar):
			# Load batch data to device
			eeg_raw = batch['eeg_raw'].to(device)  # [B,C,T] - Raw EEG data
			fmri_y = batch['fmri_y'].to(device)    # [B,O,H,W] - Target fMRI data
			
			# Ensure batch dimension consistency
			if fmri_y.ndim == 3:
				fmri_y = fmri_y.unsqueeze(0)

			# GPU Preprocessing
			time_x, chan_x, freq_x, freq_map = preprocessor(eeg_raw)

			# Forward pass with mixed precision for validation
			with autocast('cuda'):
				pred = model(time_x, chan_x, freq_x, freq_map)
				loss = criterion(pred, fmri_y)

				# Accumulate validation loss
				bs = pred.size(0)
				total_loss += loss.item() * bs
				count += bs
			
			# Update progress bar with current loss only
			avg_loss = total_loss / max(count, 1)
			
			pbar.set_postfix({
				'Loss': f'{avg_loss:.6f}'
			})

	return total_loss / max(count, 1)


# ------------------------- Main --------------------------------
def main():
	# Load configuration first
	config = load_config()
	if config is None:
		print("❌ Failed to load configuration. Using default values.")
		config = {}
	
	# Extract default values from config
	training_config = config.get('training', {})
	model_config = config.get('model', {})
	paths_config = config.get('paths', {})
	
	parser = argparse.ArgumentParser(description="Train CherryFusionNet")
	parser.add_argument('--eeg_list', type=str, required=False, default='',
		help='Path to a txt/json listing EEG npz files (or a single npz path).')
	parser.add_argument('--fmri_list', type=str, required=False, default='',
		help='Path to a txt/json listing fMRI arrays (aligned).')
	parser.add_argument('--epochs', type=int, default=training_config.get('num_epochs', 2))
	parser.add_argument('--batch_size', type=int, default=training_config.get('batch_size', 1))
	parser.add_argument('--lr', type=float, default=training_config.get('learning_rate', 1e-4))
	parser.add_argument('--lambda1', type=float, default=training_config.get('lambda1', 0.5))
	parser.add_argument('--lambda2', type=float, default=training_config.get('lambda2', 0.5))
	parser.add_argument('--num_workers', type=int, default=training_config.get('num_workers', 0))
	parser.add_argument('--save', type=str, default=paths_config.get('checkpoints', 'checkpoints/best.pth'))
	parser.add_argument('--load', type=str, default=None, help='Path to existing model to load')
	parser.add_argument('--eeg_channels', type=int, default=model_config.get('eeg_channels', 64), help='Number of EEG channels')
	parser.add_argument('--hidden_dim', type=int, default=model_config.get('hidden_dim', 64), help='Hidden dimension')
	parser.add_argument('--device', type=str, default=training_config.get('device', 'cuda'), 
						choices=['cuda', 'cpu'], help='Device to use for training')
	parser.add_argument('--fmri_channels', type=int, default=model_config.get('fmri_channels', 30), help='Number of fMRI channels')
	# Removed channel compressor arguments as it's no longer used
	args = parser.parse_args()

	# Resolve relative paths to project root to avoid accidental 'src/pre' or cwd-relative lookups
	# trainer.py lives in src/training; project_root should be two levels up
	script_dir = os.path.dirname(os.path.abspath(__file__))
	project_root = os.path.dirname(os.path.dirname(script_dir))

	def _resolve(p: str) -> str:
		if not p:
			return p
		if os.path.isabs(p):
			return p
		# Interpret relative paths relative to project root
		return os.path.abspath(os.path.join(project_root, p))

	# Resolve common path-like args
	args.save = _resolve(args.save) if hasattr(args, 'save') else args.save
	args.load = _resolve(args.load) if hasattr(args, 'load') and args.load else args.load
	# eeg_list/fmri_list may be a path to a list file or a single path; resolve if provided
	if hasattr(args, 'eeg_list') and args.eeg_list:
		args.eeg_list = _resolve(args.eeg_list)
	if hasattr(args, 'fmri_list') and args.fmri_list:
		args.fmri_list = _resolve(args.fmri_list)

	# Ensure 'pre' model directory resolves to project_root/pre when used as default
	if args.save and os.path.basename(args.save) == 'pre':
		args.save = os.path.join(project_root, 'pre')

	# Device configuration - Force CUDA GPU usage
	device_config = args.device if hasattr(args, 'device') else 'cuda'
	
	# Force CUDA usage, raise error if not available
	if device_config.lower() == 'cuda':
		if not torch.cuda.is_available():
			raise RuntimeError("CUDA is not available! Please check GPU drivers and PyTorch CUDA installation.")
		device = torch.device('cuda')
		logger.info(f"Forcing CUDA GPU usage: {torch.cuda.get_device_name()}")
		logger.info(f"CUDA Version: {torch.version.cuda}")
		logger.info(f"Available GPUs: {torch.cuda.device_count()}")
		logger.info(f"Current GPU: {torch.cuda.current_device()}")
	else:
		device = torch.device('cpu')
		logger.warning("Using CPU for training - performance will be significantly reduced")
	
	# GPU memory monitoring
	if device.type == 'cuda':
		torch.cuda.empty_cache()  # Clear GPU memory
		total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
		allocated_memory = torch.cuda.memory_allocated() / (1024**3)
		logger.info(f"GPU Total Memory: {total_memory:.2f} GB")
		logger.info(f"Currently Allocated Memory: {allocated_memory:.2f} GB")
		
		# Check if GPU memory is sufficient
		if total_memory < 4.0:
			logger.warning(f"GPU memory is limited ({total_memory:.2f} GB), consider using optimized configuration")
	
	logger.info(f"使用设备: {device}")

	def _read_list(p: str) -> List[str]:
		if not p:
			return []
		if p.endswith('.txt'):
			with open(p, 'r', encoding='utf-8') as f:
				return [line.strip() for line in f if line.strip()]
		if p.endswith('.json'):
			with open(p, 'r', encoding='utf-8') as f:
				return json.load(f)
		return [p]

	eeg_paths = _read_list(args.eeg_list)
	fmri_paths = _read_list(args.fmri_list)
	if not eeg_paths:
		logger.warning('EEG list is empty; training will run with random dummies for demonstration.')
		# Generate dummy EEG paths for testing
		eeg_paths = ['dummy_eeg_1.npz', 'dummy_eeg_2.npz', 'dummy_eeg_3.npz', 'dummy_eeg_4.npz', 'dummy_eeg_5.npz']

	# Split simple 80/20
	n = len(eeg_paths)
	split = max(1, int(0.8 * n))
	train_ds = EEGfMRIDataset(eeg_paths[:split], fmri_paths[:split] if fmri_paths else None)
	val_ds = EEGfMRIDataset(eeg_paths[split:], fmri_paths[split:] if fmri_paths else None) if n - split > 0 else EEGfMRIDataset(eeg_paths[:1], fmri_paths[:1] if fmri_paths else None)
	
	# Auto-detect fMRI channel count if data is available
	configured_fmri_channels = args.fmri_channels
	if len(train_ds) > 0:
		try:
			sample = train_ds[0]
			fmri_sample = sample.get('fmri_y') if isinstance(sample, dict) else None
			if isinstance(fmri_sample, torch.Tensor):
				detected_fmri_channels = int(fmri_sample.shape[0])
				if detected_fmri_channels != configured_fmri_channels:
					logger.warning(
						f"Detected fMRI channels ({detected_fmri_channels}) differ from configured value ({configured_fmri_channels}). Adjusting automatically."
					)
					args.fmri_channels = detected_fmri_channels
		except Exception as e:
			logger.warning(f"Unable to auto-detect fMRI channel count: {e}")

	logger.info(f"Using fMRI channels: {args.fmri_channels}")

	# Enhanced DataLoader with caching and performance optimizations
	# On Windows with H5 files, multi-processing can cause issues, so use num_workers=0
	# Check if we're using H5 files
	using_h5 = len(train_ds.eeg_list) > 0 and any(path.endswith('.h5') for path in train_ds.eeg_list)
	
	# On Windows, ALWAYS use num_workers=0 to avoid multiprocessing issues with H5 files
	# Windows uses 'spawn' method for multiprocessing which doesn't work well with H5 files
	if os.name == 'nt':  # 'nt' is Windows
		if using_h5:
			logger.warning("Detected H5 files on Windows - setting num_workers=0 to avoid multiprocessing issues")
		else:
			logger.info("Windows detected - using num_workers=0 for compatibility")
		num_workers_effective = 0
	else:
		num_workers_effective = args.num_workers
	
	loader_common_kwargs = {
		'batch_size': args.batch_size,
		'num_workers': num_workers_effective,
		'pin_memory': device.type == 'cuda' and num_workers_effective == 0  # Pin memory only with single process
	}
	if num_workers_effective > 0:
		if training_config.get('persistent_workers', True):
			loader_common_kwargs['persistent_workers'] = True
		prefetch_factor_cfg = training_config.get('prefetch_factor', 2)
		if isinstance(prefetch_factor_cfg, int) and prefetch_factor_cfg > 0:
			loader_common_kwargs['prefetch_factor'] = prefetch_factor_cfg
	
	logger.info(f"DataLoader configuration: num_workers={num_workers_effective}, pin_memory={loader_common_kwargs.get('pin_memory', False)}")
	
	train_loader = DataLoader(
		train_ds,
		shuffle=True,
		**loader_common_kwargs
	)
	val_loader = DataLoader(
		val_ds,
		shuffle=False,
		**loader_common_kwargs
	)

	# Removed compressor target shape parsing as it's no longer used

	# Create CherryFusionNet model instance
	model = CherryFusionNet(
		c_channels=args.eeg_channels,
		hidden_dim=args.hidden_dim,
		fmri_channels=args.fmri_channels,
		config=config
	)
	model.to(device)
	
	# Initialize GPU preprocessor
	preprocessor = TorchEEGPreprocessor(config).to(device)
	preprocessor.eval()  # Set to evaluation mode (no gradients needed for preprocessing)
	
	# Enable torch.compile acceleration (PyTorch 2.0+)
	# Check configuration and Triton availability
	enable_compile = config.get('training', {}).get('enable_torch_compile', True)
	triton_available = False
	
	if enable_compile:
		try:
			import triton
			triton_available = True
			logger.info(f"Triton version: {triton.__version__}")
		except ImportError:
			logger.warning("Triton not installed, skipping torch.compile")
	else:
		logger.info("torch.compile disabled in configuration")
	
	if enable_compile and triton_available:
		try:
			model = torch.compile(model, mode='max-autotune')
			logger.info("torch.compile acceleration enabled")
		except Exception as e:
			logger.warning(f"torch.compile failed: {e}")
			logger.info("Continuing with original model")
	else:
		logger.info("Using original model (no compilation acceleration)")
	
	# Load existing model if specified
	if args.load and os.path.exists(args.load):
		logger.info(f"Loading existing model from {args.load}")
		model.load_state_dict(torch.load(args.load, map_location=device))
	elif args.load:
		logger.warning(f"Model file not found: {args.load}. Starting with new model.")
	
	criterion = BalancedSSIM_MSELoss(lambda1=args.lambda1, lambda2=args.lambda2, data_range=1.0)
	optimizer = optim.AdamW(model.parameters(), lr=args.lr * 0.1)  # Reduce learning rate to prevent nan

	best_val = float('inf')
	if args.save and os.path.dirname(args.save):
		os.makedirs(os.path.dirname(args.save), exist_ok=True)

	# Initialize training metrics tracking
	train_losses = []
	val_losses = []
	training_start_time = time.time()

	print(f"\n[START] Starting Training for {args.epochs} epochs")
	print("=" * 80)
	print(f"[CONFIG] Training Configuration:")
	print(f"  - Batch Size: {args.batch_size}")
	print(f"  - Learning Rate: {args.lr}")
	print(f"  - Loss Weights: λ1={args.lambda1}, λ2={args.lambda2}")
	print(f"  - fMRI Channels: {args.fmri_channels}")
	print(f"  - Training Samples: {len(train_ds)}")
	print(f"  - Validation Samples: {len(val_ds)}")
	print(f"  - Device: {device}")
	print("=" * 80)
	
	# Test data loading before starting training
	logger.info("Testing data loading before training...")
	try:
		test_sample = train_ds[0]
		logger.info(f"Test sample loaded successfully. Keys: {list(test_sample.keys())}")
		for k, v in test_sample.items():
			if isinstance(v, torch.Tensor):
				logger.info(f"  {k}: shape={v.shape}, dtype={v.dtype}, device={v.device}")
		
		# Test DataLoader with single batch
		logger.info("Testing DataLoader with first batch...")
		test_loader = DataLoader(train_ds, batch_size=min(2, args.batch_size), shuffle=False, num_workers=0)
		test_batch = next(iter(test_loader))
		logger.info(f"Test batch loaded successfully. Keys: {list(test_batch.keys())}")
		for k, v in test_batch.items():
			if isinstance(v, torch.Tensor):
				logger.info(f"  {k}: shape={v.shape}, dtype={v.dtype}")
		
		# Test GPU preprocessing
		logger.info("Testing GPU preprocessing...")
		test_eeg = test_batch['eeg_raw'].to(device)
		with torch.no_grad():
			test_time_x, test_chan_x, test_freq_x, test_freq_map = preprocessor(test_eeg)
		logger.info("GPU preprocessing successful!")
		logger.info(f"  time_x: {test_time_x.shape}, chan_x: {test_chan_x.shape}, freq_x: {test_freq_x.shape}, freq_map: {test_freq_map.shape}")
		
		# Test model forward pass
		logger.info("Testing model forward pass...")
		with torch.no_grad():
			test_fmri = test_batch['fmri_y'].to(device)
			test_pred = model(test_time_x, test_chan_x, test_freq_x, test_freq_map)
		logger.info(f"Model forward pass successful! Output shape: {test_pred.shape}")
		
		# Clear test tensors from GPU
		del test_eeg, test_time_x, test_chan_x, test_freq_x, test_freq_map, test_fmri, test_pred
		torch.cuda.empty_cache()
		
		logger.info("All tests passed! Starting training...")
	except Exception as e:
		logger.error(f"Data loading test failed: {e}")
		import traceback
		logger.error(traceback.format_exc())
		raise RuntimeError(f"Data loading test failed: {e}. Please check your data files and configuration.") from e

	for epoch in range(1, args.epochs + 1):
		# Training phase
		train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, preprocessor, epoch)

		# Collect training metrics
		train_losses.append(train_loss)

		# Validation phase (every 5 epochs or final epoch)
		val_loss = None
		if epoch % 5 == 0 or epoch == args.epochs:
			print(f"Running validation for epoch {epoch}...")
			val_loss = validate(model, val_loader, criterion, device, preprocessor, epoch)
			val_losses.append(val_loss)
			print(f"  Validation Loss: {val_loss:.6f}")

		# Epoch summary
		if val_loss is not None:
			print(f"\n[EPOCH] Epoch {epoch}/{args.epochs} - Train: {train_loss:.6f}, Val: {val_loss:.6f}")
		else:
			print(f"\n[EPOCH] Epoch {epoch}/{args.epochs} - Train: {train_loss:.6f}")

		# Save model every few epochs to avoid frequent I/O
		if epoch % 5 == 0 or epoch == args.epochs:
			if args.save and args.save != 'pre':
				torch.save(model.state_dict(), args.save)
				print(f"  [SAVE] Model saved (Epoch {epoch})")

	training_end_time = time.time()
	total_training_time = training_end_time - training_start_time

	logger.info("Training complete.")
	print(f"\n[SUCCESS] Training Completed!")
	print(f"Total training time: {total_training_time:.2f} seconds")
	
	# Final validation and metrics calculation
	print(f"\n[METRICS] Calculating Final Performance Metrics...")
	print("=" * 60)
	
	# Run final validation
	final_val_loss = validate(model, val_loader, criterion, device, preprocessor, "Final")
	val_losses.append(final_val_loss)  # Add final validation loss
	
	# Calculate final performance metrics on validation set
	
	model.eval()
	total_ssim = 0.0
	total_mse = 0.0
	count = 0
	
	with torch.no_grad():
		for batch in tqdm(val_loader, desc="Final Metrics Calculation"):
			eeg_raw = batch['eeg_raw'].to(device)  # [B,C,T] - Raw EEG data
			fmri_y = batch['fmri_y'].to(device)    # [B,O,H,W] - Target fMRI data
			if fmri_y.ndim == 3:
				fmri_y = fmri_y.unsqueeze(0)

			# GPU Preprocessing
			time_x, chan_x, freq_x, freq_map = preprocessor(eeg_raw)

			pred = model(time_x, chan_x, freq_x, freq_map)
			
			# Calculate SSIM and MSE
			from .loss import _ssim_2d
			import torch.nn.functional as F
			
			ssim_val = _ssim_2d(pred, fmri_y, window_size=11, sigma=1.5, data_range=1.0, size_average=True)
			mse_val = F.mse_loss(pred, fmri_y)

			bs = pred.size(0)
			total_ssim += ssim_val.item() * bs
			total_mse += mse_val.item() * bs
			count += bs
	
	avg_ssim = total_ssim / max(count, 1)
	avg_mse = total_mse / max(count, 1)
	
	print(f"\nFINAL METRICS: Final Performance Metrics:")
	print("=" * 60)
	print(f"  - SSIM (Structural Similarity): {avg_ssim:.4f}")
	print(f"  - MSE (Mean Squared Error):     {avg_mse:.6f}")
	print(f"  - Final Validation Loss:        {final_val_loss:.6f}")
	print(f"  - Model saved to: {args.save}")
	print("=" * 60)

	# Generate comprehensive training report
	final_metrics = {
		'ssim': avg_ssim,
		'mse': avg_mse,
		'final_validation_loss': final_val_loss,
		'total_training_time_seconds': total_training_time,
		'epochs_completed': args.epochs,
		'model_path': args.save
	}

	# Determine model directory for report
	model_dir = os.path.dirname(args.save) if args.save and args.save != 'pre' else 'pre'
	report_path = generate_training_report(
		args, config, train_losses, val_losses, final_metrics,
		total_training_time, model_dir
	)

	print(f"\nREPORT: Training report generated: {report_path}")


if __name__ == '__main__':
	main()
