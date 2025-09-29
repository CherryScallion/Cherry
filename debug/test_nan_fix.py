#!/usr/bin/env python3
"""
Test script to verify NaN fix without regenerating data
"""

import os
import sys
# Add parent directory to path to access src module
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

import torch
import numpy as np
from src.training.trainer import EEGfMRIDataset
from src.utils.data_loader import find_slice_files
from src.models.main_model import CherryFusionNet

def test_nan_fix():
    print("Testing NaN fix...")
    
    eeg_dir = "data/EEG"
    fmri_dir = "data/fMRI"
    
    if not os.path.exists(eeg_dir) or not os.path.exists(fmri_dir):
        print("ERROR: Data directories not found!")
        return
    
    # Get sample files
    eeg_files = find_slice_files(eeg_dir)[:1]  # Use first file only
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
        
        chan_x = sample['chan_x'].unsqueeze(0)  # Add batch dimension
        time_x = sample['time_x'].unsqueeze(0)  # Add batch dimension
        freq_x = sample['freq_x'].unsqueeze(0)  # Add batch dimension
        fmri_y = sample['fmri_y'].unsqueeze(0)  # Add batch dimension
        
        print(f"Input shapes:")
        print(f"  chan_x: {chan_x.shape}")
        print(f"  time_x: {time_x.shape}")
        print(f"  freq_x: {freq_x.shape}")
        print(f"  fmri_y: {fmri_y.shape}")
        
        # Check for NaN/inf values in inputs
        print(f"\nInput data analysis:")
        print(f"  chan_x - NaN: {torch.isnan(chan_x).sum()}, Inf: {torch.isinf(chan_x).sum()}")
        print(f"  time_x - NaN: {torch.isnan(time_x).sum()}, Inf: {torch.isinf(time_x).sum()}")
        print(f"  freq_x - NaN: {torch.isnan(freq_x).sum()}, Inf: {torch.isinf(freq_x).sum()}")
        print(f"  fmri_y - NaN: {torch.isnan(fmri_y).sum()}, Inf: {torch.isinf(fmri_y).sum()}")
        
        print(f"\nInput data ranges:")
        print(f"  chan_x - min: {chan_x.min():.6f}, max: {chan_x.max():.6f}")
        print(f"  time_x - min: {time_x.min():.6f}, max: {time_x.max():.6f}")
        print(f"  freq_x - min: {freq_x.min():.6f}, max: {freq_x.max():.6f}")
        print(f"  fmri_y - min: {fmri_y.min():.6f}, max: {fmri_y.max():.6f}")
        
        # Check if we still have -inf values
        if torch.isinf(chan_x).sum() > 0 or torch.isinf(time_x).sum() > 0:
            print("\nWARNING: Still have -inf values in input data!")
            print("This means the data files still contain NaN values that get converted to -inf.")
            print("Need to regenerate data files with the fixed slice.py")
        else:
            print("\nSUCCESS: No -inf values in input data!")
            print("The NaN fix is working correctly.")
            
    except Exception as e:
        print(f"ERROR: Sample processing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_nan_fix()
