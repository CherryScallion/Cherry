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
	if isinstance(data, dict):
		# direct TR at top level
		if 'TR' in data:
			tr = float(data['TR'])
		# nested under model
		elif 'model' in data and isinstance(data['model'], dict) and 'TR' in data['model']:
			tr = float(data['model']['TR'])

	if tr is None:
		logger.warning('TR not found in config; defaulting to 2.0s')
		tr = 2.0

	return {'TR': tr}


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


def slice_fmri_by_tr(nifti_path: str) -> Generator[np.ndarray, None, None]:
	"""Yield 3D fMRI volumes (x, y, z) one at a time from a 4D NIfTI file.

	Uses nibabel's dataobj indexing to avoid loading the entire 4D volume into
	memory at once. Each yielded array is a standalone numpy array (copied).
	"""
	logger.info(f'Loading fMRI (streaming): {nifti_path}')
	img = nib.load(nifti_path)
	shape = img.shape
	if len(shape) != 4:
		raise ValueError(f'Expected 4D fMRI image, got shape {shape}')

	n_vols = shape[3]
	for i in range(n_vols):
		# Index the dataobj to pull a single volume (x,y,z)
		vol = np.asarray(img.dataobj[..., i])
		yield vol


# ------------------------- Main processing --------------------------------
def slice_and_save() -> None:
	"""Main function.

	Workflow:
	- Load TR from `configs/config.yaml` (or default to 2.0s).
	- Iterate over entries in `data/` that match `sub-` prefix.
	- For each subject, find EEG (.set) and fMRI (.nii/.nii.gz) file(s).
	- Slice EEG into TR-length segments and extract matching fMRI volumes.
	- Save slices as .npy in `data/EEG/` and `data/fMRI/` with filenames
	  `sub-<id>_slice-<idx>.npy`.
	"""
	cfg = load_config()
	tr = float(cfg.get('TR', 2.0))
	logger.info(f'Using TR={tr}s for slicing')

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

			# attempt to read raw channel names once and keep them for saving
			stored_ch_names = None
			try:
				raw_tmp = mne.io.read_raw_eeglab(eeg_file, preload=False, verbose='ERROR')
				stored_ch_names = list(raw_tmp.ch_names) if hasattr(raw_tmp, 'ch_names') else None
			except Exception:
				stored_ch_names = None

			eeg_gen = slice_eeg_by_tr(eeg_file, tr)
			fmri_gen = slice_fmri_by_tr(fmri_file)

			# Save slices for this pair; slice_idx is the index within this file pair
			saved = 0
			for slice_idx, (eeg_slice, fmri_vol) in enumerate(zip(eeg_gen, fmri_gen)):
				# reorder and pad/truncate channels to STANDARD_CHANNELS
				# eeg_slice from mne.get_data has shape (n_channels, n_times)
				orig = np.array(eeg_slice)
				if orig.ndim != 2:
					# unexpected shape, try to coerce
					orig = orig.reshape(orig.shape[0], -1)
				orig_chs = stored_ch_names if stored_ch_names is not None else []
				# build output array of shape (len(STANDARD_CHANNELS), time)
				time_len = orig.shape[1]
				out_arr = np.full((len(STANDARD_CHANNELS), time_len), np.nan, dtype=np.float32)
				# map existing channels to positions
				name_to_idx = {n: i for i, n in enumerate(orig_chs)}
				for out_i, ch in enumerate(STANDARD_CHANNELS):
					if ch in name_to_idx:
						in_idx = name_to_idx[ch]
						# copy data
						out_arr[out_i, :] = orig[in_idx, :]
				# prepare filenames
				eeg_fname = f"{subj_id}_slice-{file_idx}-{slice_idx}.npz"  # store numpy archive with data + ch_names
				fmri_fname = f"{subj_id}_slice-{file_idx}-{slice_idx}.npy"
				eeg_out = os.path.join(PROCESSED_EEG_DIR, eeg_fname)
				fmri_out = os.path.join(PROCESSED_FMRI_DIR, fmri_fname)
				try:
					# save EEG slice as .npz containing reordered/padded data and standard ch_names
					# out_arr is (64, time) following STANDARD_CHANNELS order
					np.savez(eeg_out, data=out_arr, ch_names=np.array(STANDARD_CHANNELS, dtype=object))
					np.save(fmri_out, fmri_vol)
					saved += 1
				except Exception as e:
					logger.error(f'Failed to save slices for {subj_id} file#{file_idx} slice#{slice_idx}: {e}')

			logger.info(f'Finished pair #{file_idx} for {subj_id}: saved {saved} slice pairs')
			total_saved += saved

		logger.info(f'Finished subject {subj_id}: saved {total_saved} slice pairs across {n_pairs} file pairs')


if __name__ == '__main__':
	slice_and_save()

print("Slicing complete.")