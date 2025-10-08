"""
Utility functions and classes for data loading, preprocessing and visualization.
"""

from .data_loader import (
    # Core functions (actual implementations)
    find_slice_files,
    load_single_slice,
    load_5slice_sequence,
    prepare_training_data,
    prepare_inference_data,
    
    # Data structures
    EEGSlice,
    
    # Deprecated functions (kept for backward compatibility)
    load_training_batch,
    load_for_inference,
    preprocess_complete_slice,
)

from .eeg_preprocessor import (
    branch_chan,
    branch_time,
    branch_freq,
    frequency_map,
)

# Visualization imports are optional - only import if matplotlib is available
try:
    from .viz import *
except ImportError:
    pass  # viz module requires matplotlib which may not be installed

__all__ = [
    # Core functions
    'find_slice_files',
    'load_single_slice',
    'load_5slice_sequence',
    'prepare_training_data',
    'prepare_inference_data',
    
    # Data structures
    'EEGSlice',
    
    # Preprocessing functions
    'branch_chan',
    'branch_time',
    'branch_freq',
    'frequency_map',
    
    # Deprecated functions (backward compatibility)
    'load_training_batch',
    'load_for_inference',
    'preprocess_complete_slice',
]