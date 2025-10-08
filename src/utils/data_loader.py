"""
Simple data loading utilities for Cherry_Fusion_Net.

This module handles data loading, file management, and channel standardization.
All preprocessing algorithms are handled by eeg_preprocessor.py.

Core responsibilities:
- File discovery and sorting
- Single slice loading
- 5-slice sequence loading
- Batch organization
- Channel standardization and mapping
"""

import os
import glob
import numpy as np
import yaml
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


# Global variable to store standard channels
_STANDARD_CHANNELS = None

def load_standard_channels(config_path: str = None) -> List[str]:
    """Load standard channels from config file."""
    global _STANDARD_CHANNELS
    
    if _STANDARD_CHANNELS is not None:
        return _STANDARD_CHANNELS
    
    if config_path is None:
        # Try to find config file relative to this module
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(current_dir, '..', '..', 'configs', 'config.yaml')
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        _STANDARD_CHANNELS = config.get('model', {}).get('standard_channels', [])
        if not _STANDARD_CHANNELS:
            print(f"Warning: No standard_channels found in config at {config_path}")
            _STANDARD_CHANNELS = []
            
    except Exception as e:
        print(f"Warning: Could not load config from {config_path}: {e}")
        _STANDARD_CHANNELS = []
    
    return _STANDARD_CHANNELS

def get_channel_mapping(data_channels: List[str], standard_channels: List[str] = None) -> Dict[int, int]:
    """
    Create mapping from data channel indices to standard channel indices.
    
    Args:
        data_channels: List of channel names in the input data
        standard_channels: List of standard channel names (if None, loads from config)
    
    Returns:
        Dict mapping data_channel_index -> standard_channel_index
    """
    if standard_channels is None:
        standard_channels = load_standard_channels()
    
    if not standard_channels:
        # If no standard channels defined, return identity mapping
        return {i: i for i in range(len(data_channels))}
    
    mapping = {}
    for i, ch_name in enumerate(data_channels):
        try:
            std_idx = standard_channels.index(ch_name)
            mapping[i] = std_idx
        except ValueError:
            # Channel not found in standard list, map to -1 (will be handled as padding)
            mapping[i] = -1
    
    return mapping

def standardize_channels(data: np.ndarray, data_channels: List[str], 
                        standard_channels: List[str] = None) -> Tuple[np.ndarray, List[str]]:
    """
    Standardize EEG data to use standard channel layout.
    
    Args:
        data: EEG data array of shape (channels, time)
        data_channels: List of channel names in the input data
        standard_channels: List of standard channel names (if None, loads from config)
    
    Returns:
        Tuple of (standardized_data, standard_channel_names)
        - standardized_data: shape (len(standard_channels), time)
        - standard_channel_names: List of standard channel names
    """
    if standard_channels is None:
        standard_channels = load_standard_channels()
    
    if not standard_channels:
        # If no standard channels defined, return original data
        return data, data_channels
    
    target_channels = len(standard_channels)
    time_len = data.shape[1]
    
    # Create standardized array filled with invalid values
    standardized_data = np.full((target_channels, time_len), -1e6, dtype=np.float32)
    
    # Map data channels to standard channels
    channel_mapping = get_channel_mapping(data_channels, standard_channels)
    for data_idx, std_idx in channel_mapping.items():
        if std_idx >= 0:  # Valid mapping
            standardized_data[std_idx] = data[data_idx]
        # Channels with std_idx == -1 are ignored (not in standard set)
    
    return standardized_data, standard_channels


@dataclass
class EEGSlice:
    """Single EEG slice data structure - normalized slice representation"""
    data: np.ndarray  # shape: (channels, time)
    sfreq: int        # sampling frequency
    ch_names: Optional[List[str]] = None  # channel names list
    slice_id: Optional[str] = None        # slice identifier
    is_standardized: bool = False         # whether channels are already standardized
    
    def __post_init__(self):
        """Data validation and normalization"""
        if self.data.ndim != 2:
            raise ValueError(f"EEG data must be 2D (channels, time), got shape {self.data.shape}")
        
        if self.ch_names is None:
            self.ch_names = [f"CH{i}" for i in range(self.data.shape[0])]
        
        if len(self.ch_names) != self.data.shape[0]:
            raise ValueError(f"Channel names count ({len(self.ch_names)}) doesn't match data channels ({self.data.shape[0]})")
    
    def standardize_channels(self, standard_channels: List[str] = None) -> 'EEGSlice':
        """
        Create a new EEGSlice with standardized channels.
        
        Args:
            standard_channels: List of standard channel names (if None, loads from config)
        
        Returns:
            New EEGSlice with standardized channel layout
        """
        if self.is_standardized:
            return self  # Already standardized
        
        standardized_data, std_ch_names = standardize_channels(
            self.data, self.ch_names, standard_channels
        )
        
        return EEGSlice(
            data=standardized_data,
            sfreq=self.sfreq,
            ch_names=std_ch_names,
            slice_id=self.slice_id,
            is_standardized=True
        )
    
    def to_tuple(self) -> Tuple[np.ndarray, int, Optional[List[str]]]:
        """Convert to tuple format for compatibility with existing code"""
        return (self.data, self.sfreq, self.ch_names)


def find_slice_files(data_dir: str) -> List[str]:
    """Find all slice files sorted by index."""
    if not os.path.exists(data_dir):
        return []
    
    files = glob.glob(os.path.join(data_dir, "*.npz"))
    
    # Sort files by slice index, with error handling
    def safe_extract_index(filepath):
        try:
            return _extract_slice_index(filepath)
        except Exception:
            # If extraction fails, use filename for sorting
            return 0
    
    files.sort(key=safe_extract_index)
    return files


def _extract_slice_index(filepath: str) -> int:
    """Extract slice index from filename."""
    filename = os.path.basename(filepath)
    
    # Try new format: [dataset_name]_sub-[subject_id]_[file_idx]_[slice_idx].npz
    if '_' in filename and filename.count('_') >= 3:
        parts = filename.replace('.npz', '').split('_')
        try:
            return int(parts[-1])  # Last part is slice index
        except ValueError:
            pass
    
    # Try current format: sub-03_slice-0-1.npz (this covers both old and current formats)
    if 'slice-' in filename:
        try:
            # Extract the part after 'slice-'
            slice_part = filename.split('slice-')[1].split('.')[0]
            # Split by '-' and take the last part (slice index)
            parts = slice_part.split('-')
            if len(parts) >= 2:
                return int(parts[-1])  # Last part is slice index
        except (ValueError, IndexError):
            pass
    
    # Fallback: use filename for sorting
    return 0


def load_single_slice(slice_path: str, standardize: bool = False) -> EEGSlice:
    """
    Load a single EEG slice.
    
    Args:
        slice_path: Path to the slice file
        standardize: Whether to standardize channels to standard layout
    
    Returns:
        EEGSlice object
    """
    data = np.load(slice_path, allow_pickle=True)
    
    eeg = data['eeg'] if 'eeg' in data else data['data']
    sfreq = int(data['sfreq']) if 'sfreq' in data else 250
    ch_names = data['ch_names'].tolist() if 'ch_names' in data else None
    
    slice_obj = EEGSlice(data=eeg, sfreq=sfreq, ch_names=ch_names, slice_id=os.path.basename(slice_path))
    
    if standardize:
        slice_obj = slice_obj.standardize_channels()
    
    return slice_obj


def load_5slice_sequence(current_slice_path: str, data_dir: str, standardize: bool = False) -> List[EEGSlice]:
    """
    Load 5-slice sequence: current ±2.
    
    Args:
        current_slice_path: Path to the current slice
        data_dir: Directory containing slice files
        standardize: Whether to standardize channels to standard layout
    
    Returns:
        List of EEGSlice objects
    """
    current_idx = _extract_slice_index(current_slice_path)
    all_files = find_slice_files(data_dir)
    
    # Find 5-slice sequence
    sequence_indices = _get_5slice_indices(current_idx, len(all_files))
    sequence_files = [all_files[i] for i in sequence_indices if i < len(all_files)]
    
    return [load_single_slice(f, standardize=standardize) for f in sequence_files]


def _get_5slice_indices(current_idx: int, total_files: int) -> List[int]:
    """
    Get 5-slice indices with flexible boundary handling.
    
    Algorithm:
    1. Always try to center the current slice in the 5-slice window
    2. Adjust window position based on available space
    3. Ensure current slice is always included
    
    Examples:
    - Index 0: [0,1,2,3,4] (current at start)
    - Index 1: [0,1,2,3,4] (current at 1, 1 before + 3 after)
    - Index 2: [0,1,2,3,4] (current at 2, 2 before + 2 after)
    - Index 3: [1,2,3,4,5] (current at 3, 2 before + 2 after)
    - Index n-2: [n-5,n-4,n-3,n-2,n-1] (current at n-2, 2 before + 2 after)
    - Index n-1: [n-5,n-4,n-3,n-2,n-1] (current at n-1, 3 before + 1 after)
    """
    if total_files <= 5:
        # If total files <= 5, use all available files
        return list(range(total_files))
    
    # Calculate ideal window: current_idx ± 2
    ideal_start = current_idx - 2
    ideal_end = current_idx + 3
    
    # Adjust window based on boundaries
    if ideal_start < 0:
        # Not enough files before current_idx, shift window right
        start = 0
        end = min(5, total_files)
    elif ideal_end > total_files:
        # Not enough files after current_idx, shift window left
        end = total_files
        start = max(0, end - 5)
    else:
        # Ideal window fits within boundaries
        start = ideal_start
        end = ideal_end
    
    # Ensure current_idx is included (should always be true with above logic)
    indices = list(range(start, end))
    
    # Double-check: current_idx should be in the result
    if current_idx not in indices:
        # This should never happen with correct logic, but safety check
        indices = [max(0, current_idx-2), current_idx-1, current_idx, 
                  min(total_files-1, current_idx+1), min(total_files-1, current_idx+2)]
        indices = [i for i in indices if 0 <= i < total_files]
        indices = sorted(list(set(indices)))[:5]  # Remove duplicates and limit to 5
    
    return indices


def prepare_training_data(slice_paths: List[str], data_dir: str, standardize: bool = False) -> Dict[str, List]:
    """
    Prepare raw data for training (no preprocessing).
    
    Args:
        slice_paths: List of slice file paths
        data_dir: Directory containing slice files
        standardize: Whether to standardize channels to standard layout
    
    Returns:
        Dict containing:
        - 'current_slices': List of EEGSlice for current slices
        - 'sequence_slices': List of List[EEGSlice] for 5-slice sequences
    """
    current_slices = []
    sequence_slices = []
    
    for slice_path in slice_paths:
        # Load current slice
        current_slice = load_single_slice(slice_path, standardize=standardize)
        current_slices.append(current_slice)
        
        # Load 5-slice sequence
        sequence = load_5slice_sequence(slice_path, data_dir, standardize=standardize)
        sequence_slices.append(sequence)
    
    return {
        'current_slices': current_slices,
        'sequence_slices': sequence_slices
    }


def prepare_inference_data(slice_path: str, data_dir: str, standardize: bool = False) -> Dict[str, List]:
    """
    Prepare raw data for inference (no preprocessing).
    
    Args:
        slice_path: Path to the current slice
        data_dir: Directory containing slice files
        standardize: Whether to standardize channels to standard layout
    
    Returns:
        Dict containing:
        - 'current_slice': EEGSlice for current slice
        - 'sequence_slices': List[EEGSlice] for 5-slice sequence
    """
    # Load current slice
    current_slice = load_single_slice(slice_path, standardize=standardize)
    
    # Load 5-slice sequence
    sequence_slices = load_5slice_sequence(slice_path, data_dir, standardize=standardize)
    
    return {
        'current_slice': current_slice,
        'sequence_slices': sequence_slices
    }


# Backward compatibility functions (deprecated - use eeg_preprocessor instead)
def load_training_batch(slice_paths: List[str], data_dir: str):
    """
    DEPRECATED: Use prepare_training_data() + eeg_preprocessor functions instead.
    This function is kept for backward compatibility only.
    """
    import warnings
    warnings.warn(
        "load_training_batch() is deprecated. Use prepare_training_data() + eeg_preprocessor functions instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Return raw data - preprocessing should be done by caller using eeg_preprocessor
    return prepare_training_data(slice_paths, data_dir)


def load_for_inference(slice_path: str, data_dir: str):
    """
    DEPRECATED: Use prepare_inference_data() + eeg_preprocessor functions instead.
    This function is kept for backward compatibility only.
    """
    import warnings
    warnings.warn(
        "load_for_inference() is deprecated. Use prepare_inference_data() + eeg_preprocessor functions instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Return raw data - preprocessing should be done by caller using eeg_preprocessor
    return prepare_inference_data(slice_path, data_dir)


def preprocess_complete_slice(slice_path: str, data_dir: str):
    """
    DEPRECATED: Use prepare_inference_data() + eeg_preprocessor functions instead.
    This function is kept for backward compatibility only.
    """
    import warnings
    warnings.warn(
        "preprocess_complete_slice() is deprecated. Use prepare_inference_data() + eeg_preprocessor functions instead.",
        DeprecationWarning,
        stacklevel=2
    )
    
    # Return raw data - preprocessing should be done by caller using eeg_preprocessor
    return prepare_inference_data(slice_path, data_dir)