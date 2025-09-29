#!/usr/bin/env python3
"""
Debug script to check channel alignment in branch_time
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.training.trainer import EEGfMRIDataset
from src.utils.data_loader import find_slice_files
from src.utils.eeg_preprocessor import branch_time, branch_chan, branch_freq

def debug_channel_alignment():
    print("Debugging channel alignment...")
    
    eeg_dir = "data/EEG"
    fmri_dir = "data/fMRI"
    
    if not os.path.exists(eeg_dir) or not os.path.exists(fmri_dir):
        print("ERROR: Data directories not found!")
        return
    
    # Get sample files
    eeg_files = find_slice_files(eeg_dir)[:5]  # Use first 5 files
    fmri_files = [f.replace('EEG', 'fMRI').replace('.npz', '.npy') for f in eeg_files]
    
    print(f"EEG files: {len(eeg_files)}")
    print(f"fMRI files: {len(fmri_files)}")
    
    # Create dataset
    try:
        dataset = EEGfMRIDataset(eeg_files, fmri_files)
        print(f"Dataset created successfully: {len(dataset)} samples")
    except Exception as e:
        print(f"ERROR: Dataset creation failed: {e}")
        return
    
    # Test first sample
    try:
        print("\nTesting first sample...")
        sample = dataset[0]
        
        chan_x = sample['chan_x']
        time_x = sample['time_x']
        freq_x = sample['freq_x']
        
        print(f"chan_x shape: {chan_x.shape}")
        print(f"time_x shape: {time_x.shape}")
        print(f"freq_x shape: {freq_x.shape}")
        
        # Check if all have same number of channels (first dimension after batch)
        chan_channels = chan_x.shape[0]  # [C, T]
        time_channels = time_x.shape[0]  # [C, T]
        freq_channels = freq_x.shape[0]  # [C, F, T]
        
        print(f"\nChannel counts:")
        print(f"  chan_x: {chan_channels} channels")
        print(f"  time_x: {time_channels} channels")
        print(f"  freq_x: {freq_channels} channels")
        
        if chan_channels == time_channels == freq_channels:
            print(f"OK: All branches have same channel count: {chan_channels}")
        else:
            print(f"ERROR: Channel count mismatch!")
            
    except Exception as e:
        print(f"ERROR: Sample loading failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_channel_alignment()
