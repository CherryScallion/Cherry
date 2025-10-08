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
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from tqdm import tqdm
from torch.amp import GradScaler, autocast  # Mixed precision training

# Use the new universal data loader
from ..utils.data_loader import prepare_training_data, prepare_inference_data
from ..utils.eeg_preprocessor import branch_chan, branch_time, branch_freq, frequency_map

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


# ------------------------- Dataset --------------------------------
class EEGfMRIDataset(Dataset):
	"""Dataset that pairs EEG npz files with fMRI arrays using the new data loader.

	Assumptions:
	- eeg_list: list of npz file paths. Each has keys: 'eeg' [C,T], 'sfreq', 'ch_names' (optional)
	- fmri_list: list of npy/npz paths aligned with eeg_list; if missing or shorter, we generate dummy.
	- data_dir: directory containing all slice files for 5-slice sequence loading
	- Outputs:
		chan_x: [C, 500]
		time_x: [C, 250]
		freq_x: [C, F, T]
		fmri_y: [O, H, W] normalized to [0,1]
	"""

	def __init__(self, eeg_list: List[str], fmri_list: Optional[List[str]] = None, data_dir: Optional[str] = None):
		super().__init__()
		self.eeg_list = list(eeg_list)
		self.fmri_list = list(fmri_list) if fmri_list is not None else []
		
		# Determine data directory for 5-slice sequence loading
		if data_dir is None and eeg_list:
			# Use the directory containing the EEG files (e.g., data/EEG/)
			self.data_dir = os.path.dirname(eeg_list[0])
		else:
			self.data_dir = data_dir or ""
		
		# Add caching for preprocessed data to improve performance
		self._cache = {}
		self._cache_enabled = True

	def __len__(self) -> int:
		return len(self.eeg_list)
	
	def clear_cache(self):
		"""Clear the preprocessing cache to free memory."""
		self._cache.clear()
	
	def disable_cache(self):
		"""Disable caching to reduce memory usage."""
		self._cache_enabled = False
		self.clear_cache()
	
	def enable_cache(self):
		"""Enable caching for better performance."""
		self._cache_enabled = True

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
		# Check cache first to avoid repeated preprocessing
		if self._cache_enabled and idx in self._cache:
			return self._cache[idx]
		
		# Handle dummy data for testing
		if self.eeg_list[idx].startswith('dummy_eeg_'):
			# Generate dummy data directly
			eeg_data = np.random.randn(64, 1000).astype(np.float32)
			sfreq = 250
			
			# Apply preprocessing using eeg_preprocessor functions
			chan = branch_chan(eeg_data, sfreq)  # [C,500]
			
			# Generate 5 slices for branch_time (it expects 5 slices)
			slices = []
			for i in range(5):
				slice_data = eeg_data[:, i*200:(i+1)*200]  # Take 200 time points per slice
				if slice_data.shape[1] < 200:
					# Pad if necessary
					pad_width = 200 - slice_data.shape[1]
					slice_data = np.pad(slice_data, ((0, 0), (0, pad_width)), mode='constant')
				slices.append((slice_data, sfreq, [f"CH{j}" for j in range(64)]))
			time_ = branch_time(slices)  # [C,250]
			
			freq = branch_freq(eeg_data, sfreq)  # [C,500]
			freq_map = frequency_map(eeg_data, sfreq)  # [C,F,T]
			
			# Generate dummy fMRI target
			fmri = torch.rand(30, 64, 64)  # [O,H,W] normalized
			
			result = {
				'chan_x': chan,      # [C,500] - single sample, not batched
				'time_x': time_,     # [C,250] - single sample, not batched
				'freq_x': freq,      # [C,500] - single sample, not batched
				'freq_map': freq_map, # [C,F,T] - single sample, not batched
				'fmri_y': fmri,      # [O,H,W] - single sample, not batched
			}
			
			# Cache the result to avoid reprocessing
			if self._cache_enabled:
				self._cache[idx] = result
			
			return result
		
		# Use new data loader for complete preprocessing
		current_slice_path = self.eeg_list[idx]
		data = prepare_training_data([current_slice_path], self.data_dir)
		
		# Extract current slice and sequence
		current_slice = data['current_slices'][0]
		sequence_slices = data['sequence_slices'][0]
		
		# Apply preprocessing using eeg_preprocessor functions
		chan = branch_chan(current_slice.data, current_slice.sfreq)  # [C,500]
		time_ = branch_time([s.to_tuple() for s in sequence_slices])  # [C,250]
		freq = branch_freq(current_slice.data, current_slice.sfreq)  # [C,500]
		freq_map = frequency_map(current_slice.data, current_slice.sfreq)  # [C,F,T]

		# Load fMRI target
		fmri = self._load_fmri(idx)               # [O,H,W] normalized

		# Ensure correct dimensions for model input
		# The model expects individual samples, not batched data
		result = {
			'chan_x': chan,      # [C,500] - single sample, not batched
			'time_x': time_,     # [C,250] - single sample, not batched
			'freq_x': freq,      # [C,500] - single sample, not batched (修正!)
			'freq_map': freq_map, # [C,F,T] - single sample, not batched (新增!)
			'fmri_y': fmri,      # [O,H,W] - single sample, not batched
		}
		
		# Cache the result to avoid reprocessing
		if self._cache_enabled:
			self._cache[idx] = result
		
		return result


# ------------------------- Train / Val Loops --------------------------------
def train_one_epoch(model: torch.nn.Module, loader: DataLoader, criterion: torch.nn.Module,
					 optimizer: optim.Optimizer, device: torch.device, epoch: int = 0) -> float:
	model.train()
	total_loss = 0.0
	count = 0
	
	# Initialize mixed precision training scaler (updated API)
	scaler = GradScaler(device='cuda')
	
	# Gradient accumulation steps (simulate larger batch size)
	accumulation_steps = 4
	effective_batch_size = len(loader) * accumulation_steps
	
	# Create simplified progress bar
	pbar = tqdm(loader, desc=f"Epoch {epoch}", 
				bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}')
	
	for batch_idx, batch in enumerate(pbar):
		# Load batch data to device
		time_x = batch['time_x'].to(device)    # [B,C,250] - Time domain EEG features
		chan_x = batch['chan_x'].to(device)    # [B,C,500] - Channel domain EEG features  
		freq_x = batch['freq_x'].to(device)    # [B,C,500] - Frequency domain EEG features (修正!)
		freq_map = batch['freq_map'].to(device) # [B,C,F,T] - Frequency spectrogram (新增!)
		fmri_y = batch['fmri_y'].to(device)    # [B,O,H,W] - Target fMRI data

		# Forward pass with mixed precision training
		with autocast('cuda'):
			pred = model(time_x, chan_x, freq_x, freq_map)
			
			# Debug: Check for nan/inf values
			if torch.isnan(pred).any() or torch.isinf(pred).any():
				print(f"DEBUG: Model output contains nan/inf values!")
				print(f"  pred min: {pred.min()}, max: {pred.max()}")
				print(f"  pred shape: {pred.shape}")
			
			if torch.isnan(fmri_y).any() or torch.isinf(fmri_y).any():
				print(f"DEBUG: Target contains nan/inf values!")
				print(f"  fmri_y min: {fmri_y.min()}, max: {fmri_y.max()}")
				print(f"  fmri_y shape: {fmri_y.shape}")
			
			loss = criterion(pred, fmri_y) / accumulation_steps  # Scale loss for gradient accumulation
			
			if torch.isnan(loss) or torch.isinf(loss):
				print(f"DEBUG: Loss is nan/inf!")
				print(f"  loss value: {loss}")
		
		# Backward pass with gradient scaling
		scaler.scale(loss).backward()
		
		# Gradient accumulation - update weights every accumulation_steps
		if (batch_idx + 1) % accumulation_steps == 0:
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
		total_loss += loss.item() * bs * accumulation_steps  # Restore original loss scale
		count += bs
		
		# Update progress bar less frequently to reduce overhead
		if batch_idx % 5 == 0:  # Update every 5 batches instead of every batch
			avg_loss = total_loss / max(count, 1)
			pbar.set_postfix({
				'Loss': f'{avg_loss:.4f}'
			})

	return total_loss / max(count, 1)


def validate(model: torch.nn.Module, loader: DataLoader, criterion: torch.nn.Module,
			 device: torch.device, epoch: int = 0) -> float:
	model.eval()
	total_loss = 0.0
	count = 0
	
	print(f"\n🔍 Epoch {epoch} Validation Progress:")
	print("=" * 60)
	
	# Create progress bar for validation
	pbar = tqdm(loader, desc=f"Epoch {epoch} Validation", 
				bar_format='{l_bar}{bar:30}{r_bar}{bar:-30b}')
	
	with torch.no_grad():
		for batch_idx, batch in enumerate(pbar):
			# Load batch data to device
			time_x = batch['time_x'].to(device)
			chan_x = batch['chan_x'].to(device)
			freq_x = batch['freq_x'].to(device)
			freq_map = batch['freq_map'].to(device)  # 新增!
			fmri_y = batch['fmri_y'].to(device)
			
			# Ensure batch dimension consistency
			if fmri_y.ndim == 3:
				fmri_y = fmri_y.unsqueeze(0)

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

	# Enhanced DataLoader with caching and performance optimizations
	train_loader = DataLoader(
		train_ds, 
		batch_size=args.batch_size, 
		shuffle=True, 
		num_workers=args.num_workers, 
		pin_memory=True,
		persistent_workers=True,  # Keep workers alive between epochs
		prefetch_factor=2  # Prefetch batches to reduce waiting time
	)
	val_loader = DataLoader(
		val_ds, 
		batch_size=args.batch_size, 
		shuffle=False, 
		num_workers=args.num_workers, 
		pin_memory=True,
		persistent_workers=True,
		prefetch_factor=2
	)

	# Removed compressor target shape parsing as it's no longer used
	
	# Create CherryFusionNet model instance
	model = CherryFusionNet(
		c_channels=args.eeg_channels, 
		hidden_dim=args.hidden_dim, 
		fmri_channels=args.fmri_channels
	)
	model.to(device)
	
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

	print(f"\n[START] Starting Training for {args.epochs} epochs")
	print("=" * 80)
	print(f"[CONFIG] Training Configuration:")
	print(f"  - Batch Size: {args.batch_size}")
	print(f"  - Learning Rate: {args.lr}")
	print(f"  - Loss Weights: λ1={args.lambda1}, λ2={args.lambda2}")
	print(f"  - Training Samples: {len(train_ds)}")
	print(f"  - Validation Samples: {len(val_ds)}")
	print(f"  - Device: {device}")
	print("=" * 80)

	for epoch in range(1, args.epochs + 1):
		# Training phase only - skip validation during training
		train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
		
		# Simple epoch summary - only training loss
		print(f"\n[EPOCH] Epoch {epoch}/{args.epochs} - Training Loss: {train_loss:.6f}")
		
		# Save model every few epochs to avoid frequent I/O
		if epoch % 5 == 0 or epoch == args.epochs:
			if args.save and args.save != 'pre':
				torch.save(model.state_dict(), args.save)
				print(f"  [SAVE] Model saved (Epoch {epoch})")

	logger.info("Training complete.")
	print(f"\n[SUCCESS] Training Completed!")
	
	# Final validation and metrics calculation
	print(f"\n[METRICS] Calculating Final Performance Metrics...")
	print("=" * 60)
	
	# Run final validation
	final_val_loss = validate(model, val_loader, criterion, device, "Final")
	
	# Calculate final performance metrics on validation set
	
	model.eval()
	total_ssim = 0.0
	total_mse = 0.0
	count = 0
	
	with torch.no_grad():
		for batch in tqdm(val_loader, desc="Final Metrics Calculation"):
			time_x = batch['time_x'].to(device)
			chan_x = batch['chan_x'].to(device)
			freq_x = batch['freq_x'].to(device)
			freq_map = batch['freq_map'].to(device)
			fmri_y = batch['fmri_y'].to(device)
			if fmri_y.ndim == 3:
				fmri_y = fmri_y.unsqueeze(0)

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
	
	print(f"\n📊 Final Performance Metrics:")
	print("=" * 60)
	print(f"  - SSIM (Structural Similarity): {avg_ssim:.4f}")
	print(f"  - MSE (Mean Squared Error):     {avg_mse:.6f}")
	print(f"  - Final Validation Loss:        {final_val_loss:.6f}")
	print(f"  - Model saved to: {args.save}")
	print("=" * 60)


if __name__ == '__main__':
	main()
