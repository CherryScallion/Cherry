"""
Lightweight EEG/fMRI slicer for Cherry_Fusion_Net.

This script locates subject folders under `data/` (named `sub-xx`), reads the
EEG (.set) and fMRI (.nii/.nii.gz) files for each subject, slices both modalities
into TR-length segments, and saves each slice as a .npy file.

Requirements:
 - mne
 - nibabel
 - numpy
 - pyyaml

Paths and behavior follow the user's specification in the task description.
"""

import os
import sys
import yaml
import logging
from typing import Dict, Optional, Generator
from bids import BIDSLayout

import mne
import nibabel as nib
import numpy as np

# Standard 64-channel ordering required by downstream model. Any extra channels
# from raw will be discarded; missing channels will be filled with NaN.
STANDARD_CHANNELS = [
	'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz',
	'F2', 'F4', 'F6', 'F8', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
	'FC6', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
	'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'P7', 'P5', 'P3',
	'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4',
	'PO8', 'O1', 'Oz', 'O2', 'AF7', 'AF8', 'FT7', 'FT8', 'TP7', 'TP8',
	'P9', 'P10', 'M1', 'M2'
]

# ------------------------- Logging & basic setup -------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ------------------------- Project paths & config ------------------------
# PROJECT_ROOT: parent directory of this script (assumed Cherry_Fusion_Net)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if os.path.basename(PROJECT_ROOT) != 'Cherry_Fusion_Net':
	# try to find Cherry_Fusion_Net in the path components
	parts = SCRIPT_DIR.split(os.sep)
	if 'Cherry_Fusion_Net' in parts:
		idx = parts.index('Cherry_Fusion_Net')
		PROJECT_ROOT = os.sep.join(parts[: idx + 1])
	else:
		logger.warning('Cherry_Fusion_Net not found in path; using parent directory as PROJECT_ROOT')

# Data and output paths per user's instructions
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, 'data')  # contains sub-xx folders
PROCESSED_EEG_DIR = os.path.join(PROJECT_ROOT, 'data', 'EEG')
PROCESSED_FMRI_DIR = os.path.join(PROJECT_ROOT, 'data', 'fMRI')
CONFIG_DIR = os.path.join(PROJECT_ROOT, 'configs')

# Ensure directories exist
os.makedirs(PROCESSED_EEG_DIR, exist_ok=True)
os.makedirs(PROCESSED_FMRI_DIR, exist_ok=True)
os.makedirs(CONFIG_DIR, exist_ok=True)

logger.info(f'Project root: {PROJECT_ROOT}')
logger.info(f'Raw data dir: {RAW_DATA_DIR}')
logger.info(f'Processed EEG dir: {PROCESSED_EEG_DIR}')
logger.info(f'Processed fMRI dir: {PROCESSED_FMRI_DIR}')
logger.info(f'Config dir: {CONFIG_DIR}')

# ------------------------- Config loader --------------------------------
def load_config(config_path: Optional[str] = None) -> Dict:
	"""Load configuration and return a simple dict containing 'TR'.

	The script expects a YAML file at configs/config.yaml. If the file contains
	a nested structure (e.g., model.TR), this loader will attempt to find TR
	in common locations. If TR cannot be found, a default of 2.0s is used.
	"""
	if config_path is None:
		config_path = os.path.join(CONFIG_DIR, 'config.yaml')

	if not os.path.exists(config_path):
		logger.warning(f'Config not found at {config_path}; using default TR=2.0s')
		return {'TR': 2.0}

	with open(config_path, 'r', encoding='utf-8') as f:
		data = yaml.safe_load(f)

	# Try common locations
	tr = None
	fmri_dims = None
	fmri_channels = None
	
	if isinstance(data, dict):
		# direct TR at top level
		if 'TR' in data:
			tr = float(data['TR'])
		# nested under model
		elif 'model' in data and isinstance(data['model'], dict):
			model_data = data['model']
			if 'TR' in model_data:
				tr = float(model_data['TR'])
			if 'fmri_dims' in model_data:
				fmri_dims = model_data['fmri_dims']
			if 'fmri_channels' in model_data:
				fmri_channels = model_data['fmri_channels']

	if tr is None:
		logger.warning('TR not found in config; defaulting to 2.0s')
		tr = 2.0
	
	if fmri_dims is None:
		logger.warning('fmri_dims not found in config; defaulting to [64, 64, 32]')
		fmri_dims = [64, 64, 32]
	
	if fmri_channels is None:
		logger.warning('fmri_channels not found in config; defaulting to 30')
		fmri_channels = 30

	return {'TR': tr, 'fmri_dims': fmri_dims, 'fmri_channels': fmri_channels}


# ------------------------- Slicing helpers --------------------------------
def slice_eeg_by_tr(eeg_path: str, tr: float) -> Generator[np.ndarray, None, None]:
	"""Yield EEG slices (n_channels, n_samples) of duration `tr` seconds.

	This generator reads the EEGLAB file with preload=False and yields one
	segment at a time to avoid building large arrays in memory.
	"""
	logger.info(f'Loading EEG (streaming): {eeg_path}')
	raw = mne.io.read_raw_eeglab(eeg_path, preload=False, verbose='ERROR')
	sfreq = raw.info['sfreq']
	n_channels = len(raw.ch_names)

	samples_per_slice = int(round(tr * sfreq))
	total_samples = raw.n_times
	n_slices = total_samples // samples_per_slice

	for i in range(n_slices):
		start = i * samples_per_slice
		stop = (i + 1) * samples_per_slice
		# get_data returns shape (n_channels, n_times)
		seg = raw.get_data(start=start, stop=stop)
		# yield a copy to ensure backing buffer isn't reused unexpectedly
		yield np.array(seg, copy=True)


def slice_fmri_by_tr(nifti_path: str, target_dims: tuple = (64, 64, 32), fmri_channels: int = 30) -> Generator[np.ndarray, None, None]:
	"""Yield fMRI volumes (fmri_channels, height, width) one at a time from a 4D NIfTI file.

	Uses nibabel's dataobj indexing to avoid loading the entire 4D volume into
	memory at once. Each yielded array is resampled to target_dims and converted to 
	the expected format (fmri_channels, height, width).
	
	Args:
		nifti_path: Path to 4D NIfTI file
		target_dims: Target dimensions (x, y, z) for resampling
		fmri_channels: Number of fMRI channels to output
	"""
	logger.info(f'Loading fMRI (streaming): {nifti_path}')
	img = nib.load(nifti_path)
	shape = img.shape
	if len(shape) != 4:
		raise ValueError(f'Expected 4D fMRI image, got shape {shape}')

	n_vols = shape[3]
	logger.info(f'Original fMRI shape: {shape[:3]}, target shape: {target_dims}')
	
	for i in range(n_vols):
		# Index the dataobj to pull a single volume (x,y,z)
		vol = np.asarray(img.dataobj[..., i])
		# Resample to target dimensions
		resampled_vol = resample_fmri_volume(vol, target_dims)
		
		# Convert to expected format (fmri_channels, height, width)
		target_channels = fmri_channels
		target_height = target_dims[1]
		target_width = target_dims[0]
		
		# If Z dimension is less than fmri_channels, repeat slices
		if resampled_vol.shape[2] < target_channels:
			z_slices = []
			for j in range(target_channels):
				z_idx = j % resampled_vol.shape[2]
				z_slices.append(resampled_vol[:, :, z_idx])
			fmri_data = np.stack(z_slices, axis=0)  # (fmri_channels, height, width)
		else:
			fmri_data = resampled_vol[:, :, :target_channels].transpose(2, 0, 1)  # (fmri_channels, height, width)
		
		# Ensure correct dimensions
		if fmri_data.shape != (target_channels, target_height, target_width):
			fmri_data = np.resize(fmri_data, (target_channels, target_height, target_width))
		
		yield fmri_data


def resample_fmri_volume(volume: np.ndarray, target_dims: tuple) -> np.ndarray:
	"""Resample fMRI volume to target dimensions using average pooling/interpolation.
	
	Args:
		volume: 3D fMRI volume (x, y, z)
		target_dims: Target dimensions (x, y, z)
		
	Returns:
		Resampled volume with target dimensions
	"""
	original_shape = volume.shape
	target_shape = target_dims
	
	# If already correct size, return as is
	if original_shape == target_shape:
		return volume.astype(np.float32)
	
	# Use scipy.ndimage for resampling if available, otherwise use simple interpolation
	try:
		from scipy.ndimage import zoom
		
		# Calculate zoom factors for each dimension
		zoom_factors = [target_shape[i] / original_shape[i] for i in range(3)]
		
		# Use order=1 for linear interpolation (good balance of quality and speed)
		resampled = zoom(volume, zoom_factors, order=1, mode='nearest')
		
		logger.debug(f'Resampled fMRI from {original_shape} to {resampled.shape}')
		return resampled.astype(np.float32)
		
	except ImportError:
		logger.warning('scipy not available, using simple interpolation')
		return simple_resample_3d(volume, target_shape)


def simple_resample_3d(volume: np.ndarray, target_shape: tuple) -> np.ndarray:
	"""Simple 3D resampling without scipy dependency.
	
	Args:
		volume: 3D volume to resample
		target_shape: Target shape (x, y, z)
		
	Returns:
		Resampled volume
	"""
	original_shape = volume.shape
	
	# Create coordinate grids
	x_coords = np.linspace(0, original_shape[0] - 1, target_shape[0])
	y_coords = np.linspace(0, original_shape[1] - 1, target_shape[1])
	z_coords = np.linspace(0, original_shape[2] - 1, target_shape[2])
	
	# Create meshgrid
	X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
	
	# Interpolate using nearest neighbor (simple but effective)
	resampled = np.zeros(target_shape, dtype=np.float32)
	
	for i in range(target_shape[0]):
		for j in range(target_shape[1]):
			for k in range(target_shape[2]):
				# Find nearest neighbor
				x_idx = int(round(X[i, j, k]))
				y_idx = int(round(Y[i, j, k]))
				z_idx = int(round(Z[i, j, k]))
				
				# Clamp indices to valid range
				x_idx = max(0, min(x_idx, original_shape[0] - 1))
				y_idx = max(0, min(y_idx, original_shape[1] - 1))
				z_idx = max(0, min(z_idx, original_shape[2] - 1))
				
				resampled[i, j, k] = volume[x_idx, y_idx, z_idx]
	
	logger.debug(f'Simple resampled fMRI from {original_shape} to {resampled.shape}')
	return resampled


def process_file_pair(eeg_file: str, fmri_file: str, subj_id: str, file_idx: int, tr: float, dataset_name: str, fmri_dims: tuple = (64, 64, 32), fmri_channels: int = 30) -> int:
	"""Process a single EEG-fMRI file pair and save slices.
	
	Args:
		eeg_file: Path to EEG file
		fmri_file: Path to fMRI file
		subj_id: Subject ID (e.g., 'sub-03')
		file_idx: File pair index
		tr: TR duration in seconds
		dataset_name: Dataset name for file naming
		fmri_dims: Target fMRI dimensions (x, y, z)
		fmri_channels: Number of fMRI channels to output
		
	Returns:
		Number of slice pairs saved
	"""
	# attempt to read raw channel names once and keep them for saving
	stored_ch_names = None
	try:
		raw_tmp = mne.io.read_raw_eeglab(eeg_file, preload=False, verbose='ERROR')
		stored_ch_names = list(raw_tmp.ch_names) if hasattr(raw_tmp, 'ch_names') else None
		logger.info(f'Loaded channel names for {eeg_file}: {len(stored_ch_names) if stored_ch_names else 0} channels')
	except Exception as e:
		logger.error(f'Failed to load channel names from {eeg_file}: {e}')
		stored_ch_names = None

	eeg_gen = slice_eeg_by_tr(eeg_file, tr)
	fmri_gen = slice_fmri_by_tr(fmri_file, fmri_dims, fmri_channels)

	# Save slices for this pair; slice_idx is the index within this file pair
	saved = 0
	for slice_idx, (eeg_slice, fmri_vol) in enumerate(zip(eeg_gen, fmri_gen)):
		# reorder and pad/truncate channels to STANDARD_CHANNELS
		# eeg_slice from mne.get_data has shape (n_channels, n_times)
		orig = np.array(eeg_slice)
		if orig.ndim != 2:
			# unexpected shape, try to coerce
			orig = orig.reshape(orig.shape[0], -1)
		
		# Use stored channel names if available, otherwise create generic names
		orig_chs = stored_ch_names if stored_ch_names is not None else [f'CH{i+1}' for i in range(orig.shape[0])]
		
		# Ensure we have the right number of channel names
		if len(orig_chs) != orig.shape[0]:
			logger.warning(f'Channel name count ({len(orig_chs)}) != data shape ({orig.shape[0]}), using generic names')
			orig_chs = [f'CH{i+1}' for i in range(orig.shape[0])]
		
		# build output array of shape (len(STANDARD_CHANNELS), time)
		time_len = orig.shape[1]
		out_arr = np.full((len(STANDARD_CHANNELS), time_len), 0.0, dtype=np.float32)
		
		# map existing channels to positions
		name_to_idx = {n: i for i, n in enumerate(orig_chs)}
		matched_channels = 0
		for out_i, ch in enumerate(STANDARD_CHANNELS):
			if ch in name_to_idx:
				in_idx = name_to_idx[ch]
				# copy data
				out_arr[out_i, :] = orig[in_idx, :]
				matched_channels += 1
		
		logger.debug(f'Matched {matched_channels}/{len(STANDARD_CHANNELS)} standard channels for slice {slice_idx}')
		
		# prepare filenames with new naming pattern
		# Format: [dataset_name]_sub-[subject_id]_[group_m]_[slice_n].npz/.npy
		subject_num = subj_id.split('-')[1] if '-' in subj_id else subj_id
		eeg_fname = f"{dataset_name}_sub-{subject_num}_{file_idx}_{slice_idx}.npz"
		fmri_fname = f"{dataset_name}_sub-{subject_num}_{file_idx}_{slice_idx}.npy"
		eeg_out = os.path.join(PROCESSED_EEG_DIR, eeg_fname)
		fmri_out = os.path.join(PROCESSED_FMRI_DIR, fmri_fname)
		
		try:
			# save EEG slice as .npz containing reordered/padded data and standard ch_names
			# out_arr is (64, time) following STANDARD_CHANNELS order
			# Save complete 64-channel standardized data
			np.savez(eeg_out, data=out_arr, ch_names=np.array(STANDARD_CHANNELS, dtype=object))
			np.save(fmri_out, fmri_vol)
			saved += 1
		except Exception as e:
			logger.error(f'Failed to save slices for {subj_id} file#{file_idx} slice#{slice_idx}: {e}')

	return saved


# ------------------------- Main processing --------------------------------
def slice_and_save() -> None:
	"""Main function.

	Workflow:
	- Ask user for dataset name
	- Load TR from `configs/config.yaml` (or default to 2.0s).
	- Iterate over entries in `data/` that match `sub-` prefix.
	- For each subject, find EEG (.set) and fMRI (.nii/.nii.gz) file(s).
	- Slice EEG into TR-length segments and extract matching fMRI volumes.
	- Save slices with naming pattern: [dataset_name]_sub-[subject_id]_[group_m]_[slice_n].npz/.npy
	"""
	# Ask user for dataset name
	dataset_name = input("Please enter the dataset name: ").strip()
	if not dataset_name:
		dataset_name = "dataset"
		logger.warning("No dataset name provided, using default: 'dataset'")
	
	logger.info(f'Dataset name: {dataset_name}')
	
	cfg = load_config()
	tr = float(cfg.get('TR', 2.0))
	fmri_dims = tuple(cfg.get('fmri_dims', [64, 64, 32]))
	fmri_channels = int(cfg.get('fmri_channels', 30))
	logger.info(f'Using TR={tr}s for slicing')
	logger.info(f'Using fMRI dimensions: {fmri_dims}')
	logger.info(f'Using fMRI channels: {fmri_channels}')

	# Discover subject folders inside RAW_DATA_DIR
	# Prefer reading subjects via pybids; fallback to filesystem scanning
	try:
		layout = BIDSLayout(RAW_DATA_DIR, validate=False)
		subjects = layout.get_subjects()
		logger.info(f'Found {len(subjects)} subjects via pybids')
	except Exception as e:
		logger.warning(f'pybids failed to read dataset: {e}; falling back to directory scanning')
		subjects = []

	if not subjects:
		entries = sorted(os.listdir(RAW_DATA_DIR))
		subjects = [e for e in entries if os.path.isdir(os.path.join(RAW_DATA_DIR, e)) and e.startswith('sub-')]

	if not subjects:
		logger.error(f'No subject folders found in {RAW_DATA_DIR}')
		return

	for subj in subjects:
		# subj may be '01' (pybids) or 'sub-01' (filesystem); normalize
		if isinstance(subj, str) and subj.startswith('sub-'):
			subj_id = subj
			subj_query = subj
		else:
			subj_id = f'sub-{subj}'
			subj_query = subj

		logger.info(f'Processing subject: {subj_id}')

		# Obtain lists of EEG and fMRI files via pybids when possible
		eeg_files = []
		fmri_files = []
		try:
			if 'layout' in locals():
				eeg_files = layout.get(subject=subj_query, datatype='eeg', extension=['.set', '.edf', '.bdf'], return_type='filename')
				fmri_files = layout.get(subject=subj_query, datatype='func', suffix='bold', extension=['.nii.gz', '.nii'], return_type='filename')
		except Exception:
			eeg_files = []
			fmri_files = []

		# Filesystem fallback: scan subj directory for matching files
		subdir = os.path.join(RAW_DATA_DIR, subj_id)
		if os.path.isdir(subdir):
			# list directory once
			dir_list = sorted(os.listdir(subdir))
			if not eeg_files:
				for ext in ('.set', '.edf', '.bdf'):
					eeg_files.extend([os.path.join(subdir, f) for f in dir_list if f.lower().endswith(ext)])
			if not fmri_files:
				for ext in ('.nii', '.nii.gz'):
					fmri_files.extend([os.path.join(subdir, f) for f in dir_list if f.lower().endswith(ext)])

		# Log discovered files for debugging
		logger.info(f'[FILES] subj={subj_id} eeg_files={eeg_files} fmri_files={fmri_files}')

		if not eeg_files and not fmri_files:
			logger.warning(f'No EEG or fMRI files found for {subj_id}; skipping')
			continue

		# Pair files by index and process each pair
		n_pairs = min(len(eeg_files), len(fmri_files))
		if n_pairs == 0:
			logger.warning(f'No matching EEG-fMRI pairs for {subj_id} (eeg={len(eeg_files)}, fmri={len(fmri_files)}); skipping')
			continue

		total_saved = 0
		for file_idx in range(n_pairs):
			eeg_file = eeg_files[file_idx]
			fmri_file = fmri_files[file_idx]
			logger.info(f'Pair #{file_idx} for {subj_id}: EEG={eeg_file}, fMRI={fmri_file}')

			# Process this file pair
			saved = process_file_pair(eeg_file, fmri_file, subj_id, file_idx, tr, dataset_name, fmri_dims, fmri_channels)
			total_saved += saved
			logger.info(f'Finished pair #{file_idx} for {subj_id}: saved {saved} slice pairs')

		logger.info(f'Finished subject {subj_id}: saved {total_saved} slice pairs across {n_pairs} file pairs')


if __name__ == '__main__':
	slice_and_save()

print("Slicing complete.")