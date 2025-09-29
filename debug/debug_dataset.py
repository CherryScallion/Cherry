#!/usr/bin/env python3
"""
Debug script to check what happens in the training dataset
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.training.trainer import EEGfMRIDataset
from src.utils.data_loader import find_slice_files

def debug_training_dataset():
    print("Debugging training dataset...")
    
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
        print(f"Sample keys: {list(sample.keys())}")
        
        for key, value in sample.items():
            print(f"{key}: {value.shape}")
            
    except Exception as e:
        print(f"ERROR: Sample loading failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_training_dataset()
