#!/usr/bin/env python3
"""
Debug script to check original EEG channel names
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import mne
import numpy as np

def debug_original_eeg():
    print("Checking original EEG channel names...")
    
    # Check if there are any .set files in the data directory
    data_dir = "data"
    if not os.path.exists(data_dir):
        print("ERROR: Data directory not found!")
        return
    
    # Look for .set files
    set_files = []
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.set'):
                set_files.append(os.path.join(root, file))
    
    print(f"Found {len(set_files)} .set files")
    
    if len(set_files) == 0:
        print("No .set files found. Checking if there are any EEG files...")
        # Check for other EEG formats
        for root, dirs, files in os.walk(data_dir):
            for file in files:
                if file.endswith(('.edf', '.bdf')):
                    print(f"Found EEG file: {os.path.join(root, file)}")
        return
    
    # Check first .set file
    first_set_file = set_files[0]
    print(f"\nChecking first .set file: {first_set_file}")
    
    try:
        raw = mne.io.read_raw_eeglab(first_set_file, preload=False, verbose='ERROR')
        print(f"Successfully loaded EEG file")
        print(f"Sampling frequency: {raw.info['sfreq']} Hz")
        print(f"Number of channels: {len(raw.ch_names)}")
        print(f"Channel names: {raw.ch_names}")
        
        # Check if channels match STANDARD_CHANNELS
        STANDARD_CHANNELS = [
            'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz',
            'F2', 'F4', 'F6', 'F8', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
            'FC6', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
            'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'P7', 'P5', 'P3',
            'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4',
            'PO8', 'O1', 'Oz', 'O2', 'AF7', 'AF8', 'FT7', 'FT8', 'TP7', 'TP8',
            'P9', 'P10', 'M1', 'M2'
        ]
        
        print(f"\nSTANDARD_CHANNELS length: {len(STANDARD_CHANNELS)}")
        print(f"Original channels length: {len(raw.ch_names)}")
        
        # Find matching channels
        matching_channels = set(raw.ch_names) & set(STANDARD_CHANNELS)
        missing_channels = set(STANDARD_CHANNELS) - set(raw.ch_names)
        extra_channels = set(raw.ch_names) - set(STANDARD_CHANNELS)
        
        print(f"Matching channels: {len(matching_channels)}")
        print(f"Missing channels: {len(missing_channels)} - {sorted(missing_channels)}")
        print(f"Extra channels: {len(extra_channels)} - {sorted(extra_channels)}")
        
    except Exception as e:
        print(f"ERROR: Failed to load .set file: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_original_eeg()
