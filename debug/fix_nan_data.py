#!/usr/bin/env python3
"""
Script to fix NaN values in existing data files
"""

import os
import numpy as np
import glob

def fix_nan_in_data_files():
    print("Fixing NaN values in existing data files...")
    
    eeg_dir = "data/EEG"
    fmri_dir = "data/fMRI"
    
    if not os.path.exists(eeg_dir):
        print(f"ERROR: EEG directory {eeg_dir} not found!")
        return
    
    # Get all EEG files
    eeg_files = glob.glob(os.path.join(eeg_dir, "*.npz"))
    print(f"Found {len(eeg_files)} EEG files")
    
    if len(eeg_files) == 0:
        print("No EEG files found!")
        return
    
    fixed_count = 0
    
    for i, eeg_file in enumerate(eeg_files[:10]):  # Process first 10 files for testing
        try:
            print(f"Processing {i+1}/10: {os.path.basename(eeg_file)}")
            
            # Load the file
            data = np.load(eeg_file, allow_pickle=True)
            eeg_data = data['data']
            ch_names = data['ch_names']
            
            print(f"  Original shape: {eeg_data.shape}")
            print(f"  NaN count: {np.isnan(eeg_data).sum()}")
            print(f"  Inf count: {np.isinf(eeg_data).sum()}")
            
            # Fix NaN values by replacing with 0
            nan_mask = np.isnan(eeg_data)
            eeg_data[nan_mask] = 0.0
            
            # Fix -inf values by replacing with 0
            inf_mask = np.isinf(eeg_data)
            eeg_data[inf_mask] = 0.0
            
            print(f"  After fix - NaN count: {np.isnan(eeg_data).sum()}")
            print(f"  After fix - Inf count: {np.isinf(eeg_data).sum()}")
            print(f"  Range: min={eeg_data.min():.6f}, max={eeg_data.max():.6f}")
            
            # Save the fixed file
            np.savez(eeg_file, data=eeg_data, ch_names=ch_names)
            fixed_count += 1
            
        except Exception as e:
            print(f"  ERROR processing {eeg_file}: {e}")
    
    print(f"\nFixed {fixed_count} files")
    
    # Test the fixed data
    print("\nTesting fixed data...")
    test_file = eeg_files[0]
    data = np.load(test_file, allow_pickle=True)
    eeg_data = data['data']
    
    print(f"Test file: {os.path.basename(test_file)}")
    print(f"Shape: {eeg_data.shape}")
    print(f"NaN count: {np.isnan(eeg_data).sum()}")
    print(f"Inf count: {np.isinf(eeg_data).sum()}")
    print(f"Range: min={eeg_data.min():.6f}, max={eeg_data.max():.6f}")

if __name__ == "__main__":
    fix_nan_in_data_files()

