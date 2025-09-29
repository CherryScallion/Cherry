#!/usr/bin/env python3
"""
Debug script to check what's actually saved in the slice files
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np

def debug_saved_slices():
    print("Checking what's actually saved in slice files...")
    
    eeg_dir = "data/EEG"
    if not os.path.exists(eeg_dir):
        print("ERROR: EEG directory not found!")
        return
    
    # Get first few files
    eeg_files = [f for f in os.listdir(eeg_dir) if f.endswith('.npz')][:5]
    print(f"Checking first {len(eeg_files)} files:")
    
    for i, filename in enumerate(eeg_files):
        file_path = os.path.join(eeg_dir, filename)
        print(f"\n--- File {i+1}: {filename} ---")
        
        try:
            data = np.load(file_path, allow_pickle=True)
            print(f"Keys in file: {list(data.keys())}")
            
            if 'data' in data:
                data_shape = data['data'].shape
                print(f"Data shape: {data_shape}")
                print(f"Channels: {data_shape[0]}")
                
                # Check if it matches STANDARD_CHANNELS length
                if data_shape[0] == 64:
                    print("OK: Has 64 channels (matches STANDARD_CHANNELS)")
                else:
                    print(f"WARNING: Has {data_shape[0]} channels, expected 64")
            
            if 'ch_names' in data:
                ch_names = data['ch_names']
                print(f"Channel names: {len(ch_names)}")
                print(f"First 10: {ch_names[:10]}")
                print(f"Last 10: {ch_names[-10:]}")
                
                # Check if it matches STANDARD_CHANNELS
                expected_channels = [
                    'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz',
                    'F2', 'F4', 'F6', 'F8', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
                    'FC6', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
                    'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'P7', 'P5', 'P3',
                    'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4',
                    'PO8', 'O1', 'Oz', 'O2', 'AF7', 'AF8', 'FT7', 'FT8', 'TP7', 'TP8',
                    'P9', 'P10', 'M1', 'M2'
                ]
                
                if len(ch_names) == len(expected_channels):
                    print("OK: Channel count matches STANDARD_CHANNELS")
                else:
                    print(f"WARNING: Channel count {len(ch_names)} != {len(expected_channels)}")
                
                # Check if channel names match
                if list(ch_names) == expected_channels:
                    print("OK: Channel names match STANDARD_CHANNELS exactly")
                else:
                    print("WARNING: Channel names don't match STANDARD_CHANNELS")
                    # Find differences
                    ch_set = set(ch_names)
                    expected_set = set(expected_channels)
                    missing = expected_set - ch_set
                    extra = ch_set - expected_set
                    if missing:
                        print(f"Missing channels: {sorted(missing)}")
                    if extra:
                        print(f"Extra channels: {sorted(extra)}")
            
        except Exception as e:
            print(f"ERROR: Failed to load file: {e}")

if __name__ == "__main__":
    debug_saved_slices()
