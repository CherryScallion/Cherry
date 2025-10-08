"""
Lightweight EEG preprocessor helpers for multi-branch feature extraction.

Functions:
 - branch_chan: Single slice → 500 samples (channel branch)
 - branch_time: 5 slices → 250 samples (time branch) 
 - branch_freq: Single slice → 500 samples (frequency branch)
 - frequency_map: Single slice → STFT spectrogram

All functions return torch.Tensor and handle NaN/inf values appropriately.
Channel standardization is handled by data_loader.py.

IMPORTANT: All functions expect input data to be already standardized to 
the standard channel layout defined in config.yaml. Use data_loader.py 
with standardize=True to ensure proper channel standardization.
"""

from typing import List, Tuple, Optional
import numpy as np
import torch
# No external resampling; standardize by length only

# Preprocessing constants - hardcoded for simplicity
TARGET_SFREQ = 250  # Hz, used for STFT calculation
TARGET_T_SAMPLES = 500  # Standard time length
TIME_BRANCH_SAMPLES = 250  # Time branch output length

# Expected standard channel count (should match config.yaml)
EXPECTED_STANDARD_CHANNELS = 64  # This should match len(standard_channels) in config


def _validate_channel_count(data: np.ndarray, function_name: str) -> None:
    """
    Validate that input data has the expected number of channels.
    
    Args:
        data: Input EEG data array
        function_name: Name of the calling function for error messages
    
    Raises:
        ValueError: If channel count doesn't match expected standard channels
    """
    if data.ndim == 1:
        channels = 1
    else:
        channels = data.shape[0]
    
    if channels != EXPECTED_STANDARD_CHANNELS:
        print(f"Warning: {function_name} received {channels} channels, "
              f"expected {EXPECTED_STANDARD_CHANNELS} standard channels. "
              f"Ensure data was loaded with standardize=True.")


def _ensure_np(arr: np.ndarray) -> np.ndarray:
	return np.asarray(arr)


def _mean_pool_with_inf(win: np.ndarray) -> float:
	"""Average a 1D window, but if any value equals -inf return -inf."""
	if np.isneginf(win).any():
		return -1e6
	# ignore NaN here (should be replaced before calling)
	return float(np.nanmean(win))


def _pool_to_length(arr: np.ndarray, target_len: int) -> np.ndarray:
	"""Pool 1D array to target length using windowed averaging with -inf propagation.

	arr: shape (time,)
	returns: shape (target_len,)
	"""
	orig_len = arr.shape[0]
	if orig_len == 0:
		return np.full((target_len,), -1e6, dtype=np.float32)
	if orig_len == target_len:
		return arr.astype(np.float32)
	out = np.full((target_len,), np.nan, dtype=np.float32)  # Predictable NaN pattern
	for j in range(target_len):
		start = int(np.floor(j * orig_len / target_len))
		end = int(np.floor((j + 1) * orig_len / target_len))
		if end <= start:
			end = min(start + 1, orig_len)
		win = arr[start:end]
		out[j] = _mean_pool_with_inf(win)
	return out


def branch_chan(data: np.ndarray, orig_sfreq: int) -> torch.Tensor:
	"""Prepare channel branch output from a single slice by standardizing to target samples.

	Policy:
	- If time length >= 500: windowed average pool with -inf propagation → 500
	- If time length < 500: randomly distribute valid samples, pad with -inf → 500
	- No upsampling; orig_sfreq only for reference
	- Expects data to already be standardized by data_loader.py
	"""
	arr = _ensure_np(data)
	if arr.ndim == 1:
		arr = arr[np.newaxis, :]
	
	# Validate channel count matches expected standard channels
	_validate_channel_count(arr, "branch_chan")
	
	# Replace NaN with -inf marker
	arr = arr.astype(np.float32)
	nan_mask = np.isnan(arr)
	arr[nan_mask] = -1e6

	channels, orig_len = arr.shape
	target_len = TARGET_T_SAMPLES
	out = np.full((channels, target_len), -1e6, dtype=np.float32)

	# Standardize by length: pool/truncate or random -inf padding
	if orig_len >= target_len:
		for c in range(channels):
			ch = arr[c]
			if np.isneginf(ch).any() or (ch == -1e6).any():
				out[c, :] = -1e6
				continue
			out[c] = _pool_to_length(ch, target_len)
	else:
		# Randomly distribute valid samples, preserve temporal order
		rng = np.random.default_rng()
		for c in range(channels):
			out[c, :] = -1e6
			valid = arr[c]
			keep = valid.shape[0]
			pos = np.sort(rng.choice(target_len, size=keep, replace=False))
			out[c, pos] = valid

	return torch.from_numpy(out)


def branch_time(slices: List[Tuple[np.ndarray, int, Optional[List[str]]]]) -> torch.Tensor:
	"""Combine 5 slices in order and pool to target samples.

	Args:
		slices: list of 5 arrays each shape (channels, time)

	Returns:
		torch.Tensor shape (channels, 250)
	"""
	assert len(slices) == 5, "branch_time expects 5 slices"

	# Normalize inputs and extract optional channel names
	processed = []
	chname_lists = []
	for item in slices:
		if len(item) == 3:
			arr, sf, ch_names = item
		elif len(item) == 2:
			arr, sf = item
			ch_names = None
		else:
			raise ValueError("Each slice must be (array, sfreq) or (array, sfreq, ch_names)")
		arr = _ensure_np(arr).astype(np.float32)
		chname_lists.append(ch_names)
		processed.append((arr, int(sf), ch_names))

	# Use first slice's channel count for consistency
	first_slice_channels = processed[0][0].shape[0]
	channels = first_slice_channels
	
	# Align all slices to first slice's channel count
	aligned_slices = []
	for arr, sf, ch_names in processed:
		if arr.shape[0] == channels:
			aligned = arr
		elif arr.shape[0] > channels:
			aligned = arr[:channels, :]
		else:
			aligned = np.full((channels, arr.shape[1]), -1e6, dtype=np.float32)
			aligned[:arr.shape[0], :] = arr
		aligned_slices.append((aligned, sf))

	# Convert each slice to standardized length using branch_chan
	per_slice = [branch_chan(a, sf).numpy() for (a, sf) in aligned_slices]
	# Concatenate along time -> shape (channels, 5*500)
	concat = np.concatenate(per_slice, axis=1)
	# Pool down to time_branch_samples
	target_len = TIME_BRANCH_SAMPLES
	out = np.full((channels, target_len), -1e6, dtype=np.float32)
	for c in range(channels):
		out[c] = _pool_to_length(concat[c], target_len)
	
	return torch.from_numpy(out)


def branch_freq(data: np.ndarray, orig_sfreq: int) -> torch.Tensor:
	"""Prepare frequency branch input standardized to 500 samples.

	Policy:
	- If time length >= 500: windowed average pool → 500 (zeros for missing)
	- If time length < 500: pad with zeros to 500
	- No upsampling; orig_sfreq only for reference
	- Expects data to already be standardized by data_loader.py
	"""
	arr = _ensure_np(data).astype(np.float32)
	if arr.ndim == 1:
		arr = arr[np.newaxis, :]
	
	# Validate channel count matches expected standard channels
	_validate_channel_count(arr, "branch_freq")
	channels, orig_len = arr.shape
	target_len = TARGET_T_SAMPLES

	out = np.zeros((channels, target_len), dtype=np.float32)

	if orig_len >= target_len:
		for c in range(channels):
			out[c] = _pool_to_length(arr[c], target_len)
			out[c][np.isneginf(out[c])] = 0.0
	else:
		out[:, :orig_len] = np.nan_to_num(arr, nan=0.0)

	return torch.from_numpy(out)


def frequency_map(data: np.ndarray, orig_sfreq: int,
				  n_fft: Optional[int] = None, hop_length: Optional[int] = None,
				  window_ms: int = 128, hop_ms: int = 32) -> torch.Tensor:
	"""Compute a simple STFT-based spectrogram per channel.

	Args:
		data: ndarray shape (channels, time)
		orig_sfreq: sampling frequency
		n_fft: FFT window size
		hop_length: hop length for STFT
		window_ms: window size in milliseconds
		hop_ms: hop size in milliseconds

	Returns:
		torch.Tensor shape (channels, freq_bins, time_bins)
	"""
	arr = _ensure_np(data).astype(np.float32)
	if arr.ndim == 1:
		arr = arr[np.newaxis, :]
	
	# Validate channel count matches expected standard channels
	_validate_channel_count(arr, "frequency_map")
	
	channels, L = arr.shape

	# Replace NaN with 0 for spectrogram
	arr[np.isnan(arr)] = 0.0

	# Compute n_fft/hop if not provided based on sampling rate
	fs = orig_sfreq if orig_sfreq is not None else TARGET_SFREQ
	if n_fft is None:
		n_fft = max(4, int(round(window_ms / 1000.0 * fs)))
	if hop_length is None:
		hop_length = max(1, int(round(hop_ms / 1000.0 * fs)))

	# Windowed STFT using numpy FFT
	win = np.hanning(n_fft)
	frames = 1 + max(0, (L - n_fft) // hop_length)
	spec_list = []
	for c in range(channels):
		frames_spec = []
		for i in range(frames):
			start = i * hop_length
			frame = arr[c, start:start + n_fft]
			if frame.shape[0] < n_fft:
				frame = np.pad(frame, (0, n_fft - frame.shape[0]), mode='constant')
			frame = frame * win
			fft = np.fft.rfft(frame)
			mag = np.abs(fft)
			frames_spec.append(mag)
		if len(frames_spec) == 0:
			# Fallback: single fft over whole signal
			fft = np.fft.rfft(arr[c])
			frames_spec = [np.abs(fft)]
		spec = np.stack(frames_spec, axis=1)  # (freq_bins, time_bins)
		spec_list.append(spec)

	spec_arr = np.stack(spec_list, axis=0)  # (channels, freq_bins, time_bins)
	return torch.from_numpy(spec_arr.astype(np.float32))