"""
Model training and evaluation logic.
"""

import torch
from torch.utils.data import DataLoader
from ..utils.viz import SummaryWriter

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