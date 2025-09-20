"""
Lightweight EEG preprocessor helpers used by the main model.

This module does NOT perform any file I/O. The caller (trainer / main_model)
should load `.npz` files and pass the `data` arrays to these functions.

Functions:
 - branch_chan(array, orig_sfreq)
 - branch_time(list_of_arrays)
 - branch_freq(array, orig_sfreq)
 - frequency_map(array, orig_sfreq)

Behavior summary (per user spec):
 - target per-slice TR = 2.0s, target per-slice sampling = 250 Hz -> 500 samples
 - branch_chan: NaN -> -inf; if input longer than 500 -> avg-pool windows -> if any -inf in window -> -inf; if shorter -> pad with -inf to length 500
 - branch_time: accept list of 5 slices (in order), concatenate then avg-pool down to 250 samples (total TR=10s); NaN -> -inf; pooling propagates -inf
 - branch_freq: downsample by avg-pool if longer, otherwise pad with zeros (random-zero fill simplified to zeros)
 - frequency_map: simple STFT-based spectrogram (no extra normalization)

All functions return torch.Tensor.
"""

from typing import List, Tuple, Optional
import numpy as np
import torch
from scipy.signal import resample_poly


# constants
TARGET_SFREQ = 250  # Hz
TARGET_T_SEC = 2.0  # seconds per slice
TARGET_T_SAMPLES = int(TARGET_SFREQ * TARGET_T_SEC)  # 500


def _ensure_np(arr: np.ndarray) -> np.ndarray:
	return np.asarray(arr)


def _mean_pool_with_inf(win: np.ndarray) -> float:
	"""Average a 1D window, but if any value equals -inf return -inf."""
	if np.isneginf(win).any():
		return -np.inf
	# ignore NaN here (should be replaced before calling)
	return float(np.nanmean(win))


def _pool_to_length(arr: np.ndarray, target_len: int) -> np.ndarray:
	"""Pool 1D array to target length using windowed averaging with -inf propagation.

	arr: shape (time,)
	returns: shape (target_len,)
	"""
	orig_len = arr.shape[0]
	if orig_len == 0:
		return np.full((target_len,), -np.inf, dtype=np.float32)
	if orig_len == target_len:
		return arr.astype(np.float32)
	out = np.full((target_len,), np.nan, dtype=np.float32)
	for j in range(target_len):
		start = int(np.floor(j * orig_len / target_len))
		end = int(np.floor((j + 1) * orig_len / target_len))
		if end <= start:
			end = min(start + 1, orig_len)
		win = arr[start:end]
		out[j] = _mean_pool_with_inf(win)
	return out


def branch_chan(data: np.ndarray, orig_sfreq: int) -> torch.Tensor:
	"""Prepare branch_chan output from a single slice.

	Args:
		data: ndarray shape (channels, time)
		orig_sfreq: original sampling rate of `data` in Hz

	Returns:
		torch.Tensor shape (channels, TARGET_T_SAMPLES)
	"""
	arr = _ensure_np(data)
	if arr.ndim == 1:
		arr = arr[np.newaxis, :]
	# replace NaN with -inf as required
	arr = arr.astype(np.float32)
	nan_mask = np.isnan(arr)
	arr[nan_mask] = -np.inf

	channels, orig_len = arr.shape
	target_len = TARGET_T_SAMPLES

	out = np.full((channels, target_len), -np.inf, dtype=np.float32)

	# If original sampling rate is higher than target, perform anti-aliased resampling
	if orig_sfreq > TARGET_SFREQ:
		# resample each channel to approximate target sampling rate
		for c in range(channels):
			ch = arr[c]
			# propagate -inf: if any -inf present, mark whole channel as missing
			if np.isneginf(ch).any():
				out[c, :] = -np.inf
				continue
			# replace NaN with 0 for filtering, will be real values
			ch = np.nan_to_num(ch, nan=0.0)
			# resample_poly from orig_sfreq -> TARGET_SFREQ
			try:
				res = resample_poly(ch, TARGET_SFREQ, orig_sfreq)
			except Exception:
				# fallback: windowed pooling
				res = _pool_to_length(ch, int(round(len(ch) * TARGET_SFREQ / orig_sfreq)))
			# now ensure length matches target_len
			if res.shape[0] != target_len:
				res = _pool_to_length(res, target_len)
			out[c, :] = res
	else:
		# orig_sfreq <= TARGET_SFREQ: do not interpolate, follow spec: copy then pad with -inf
		if orig_len >= target_len:
			for c in range(channels):
				ch = arr[c]
				if np.isneginf(ch).any():
					out[c, :] = -np.inf
					continue
				out[c] = _pool_to_length(ch, target_len)
		else:
			out[:, :orig_len] = arr

	return torch.from_numpy(out)


def branch_time(slices: List[Tuple[np.ndarray, int, Optional[List[str]]]]) -> torch.Tensor:
	"""Combine 5 slices in order and pool to 250 samples (TR=10s total).

	Args:
		slices: list of 5 arrays each shape (channels, time)

	Returns:
		torch.Tensor shape (channels, 250)
	"""
	"""Combine 5 slices in order and produce a (channels, 250) tensor.

	slices: list of 5 tuples (array, sfreq, optional ch_names list)
	"""
	assert len(slices) == 5, "branch_time expects 5 slices"

	# normalize inputs and extract optional channel names
	processed = []  # will hold aligned arrays per slice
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

	# build superset channel list if any ch_names provided
	superset = None
	if any(ch is not None for ch in chname_lists):
		# start with first non-None list then add any new names encountered
		superset = []
		for chs in chname_lists:
			if chs is None:
				continue
			for ch in chs:
				if ch not in superset:
					superset.append(ch)

	# if superset is None, ensure all slices have same channel count
	if superset is None:
		counts = [p[0].shape[0] for p in processed]
		if not all(c == counts[0] for c in counts):
			raise ValueError("Slices have different channel counts and no ch_names were provided")
		channels = counts[0]
	else:
		channels = len(superset)

	# align each slice to superset channels, filling missing with NaN (will be turned to -inf by branch_chan)
	aligned_slices = []
	for arr, sf, ch_names in processed:
		if superset is None:
			aligned = arr
		else:
			# build mapping from ch_names to indices
			name_to_idx = {n: i for i, n in enumerate(ch_names)} if ch_names else {}
			aligned = np.full((channels, arr.shape[1]), np.nan, dtype=np.float32)
			for i, ch in enumerate(superset):
				if ch in name_to_idx:
					aligned[i, :] = arr[name_to_idx[ch], :]
				else:
					aligned[i, :] = np.nan
		aligned_slices.append((aligned, sf))

	# Now convert each aligned slice to per-slice standardized length using branch_chan semantics
	per_slice = [branch_chan(a, sf).numpy() for (a, sf) in aligned_slices]
	# concatenate along time -> shape (channels, 5*500)
	concat = np.concatenate(per_slice, axis=1)
	# pool down to 250
	target_len = 250
	out = np.full((channels, target_len), -np.inf, dtype=np.float32)
	for c in range(channels):
		out[c] = _pool_to_length(concat[c], target_len)

	return torch.from_numpy(out)


def branch_freq(data: np.ndarray, orig_sfreq: int) -> torch.Tensor:
	"""Prepare branch_freq: downsample by pooling if longer, otherwise pad with zeros.

	Args:
		data: ndarray shape (channels, time)
		orig_sfreq: original sampling rate

	Returns:
		torch.Tensor shape (channels, TARGET_T_SAMPLES)
	"""
	arr = _ensure_np(data).astype(np.float32)
	if arr.ndim == 1:
		arr = arr[np.newaxis, :]
	channels, orig_len = arr.shape
	target_len = TARGET_T_SAMPLES

	out = np.zeros((channels, target_len), dtype=np.float32)

	if orig_sfreq > TARGET_SFREQ:
		for c in range(channels):
			ch = arr[c]
			if np.isneginf(ch).any():
				out[c, :] = 0.0
				continue
			ch = np.nan_to_num(ch, nan=0.0)
			try:
				res = resample_poly(ch, TARGET_SFREQ, orig_sfreq)
			except Exception:
				res = _pool_to_length(ch, int(round(len(ch) * TARGET_SFREQ / orig_sfreq)))
			if res.shape[0] != target_len:
				# pool or pad/truncate as needed
				if res.shape[0] > target_len:
					res = _pool_to_length(res, target_len)
				else:
					tmp = np.zeros((target_len,), dtype=np.float32)
					tmp[:res.shape[0]] = res
					res = tmp
			res[np.isneginf(res)] = 0.0
			out[c] = res
	else:
		# orig_sfreq <= target: copy then zero-pad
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
		orig_sfreq: unused here but kept for API consistency

	Returns:
		torch.Tensor shape (channels, freq_bins, time_bins)
	"""
	arr = _ensure_np(data).astype(np.float32)
	if arr.ndim == 1:
		arr = arr[np.newaxis, :]
	channels, L = arr.shape

	# replace NaN with 0 for spectrogram (no normalization per spec)
	arr[np.isnan(arr)] = 0.0

	# compute n_fft/hop if not provided based on sampling rate
	fs = orig_sfreq if orig_sfreq is not None else TARGET_SFREQ
	if n_fft is None:
		n_fft = max(4, int(round(window_ms / 1000.0 * fs)))
	if hop_length is None:
		hop_length = max(1, int(round(hop_ms / 1000.0 * fs)))

	# windowed STFT using numpy FFT
	win = np.hanning(n_fft)
	# compute number of frames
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
			# fallback: single fft over whole signal
			fft = np.fft.rfft(arr[c])
			frames_spec = [np.abs(fft)]
		spec = np.stack(frames_spec, axis=1)  # (freq_bins, time_bins)
		spec_list.append(spec)

	spec_arr = np.stack(spec_list, axis=0)  # (channels, freq_bins, time_bins)
	return torch.from_numpy(spec_arr.astype(np.float32))

