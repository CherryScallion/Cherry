#!/usr/bin/env python3
"""
Debug script to check EEG channel counts
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
from src.utils.data_loader import load_single_slice, find_slice_files

def debug_eeg_channels():
    print("Debugging EEG channel counts...")
    
    eeg_dir = "data/EEG"
    if not os.path.exists(eeg_dir):
        print("ERROR: EEG directory not found!")
        return
    
    # Get first file
    eeg_files = find_slice_files(eeg_dir)
    if len(eeg_files) == 0:
        print("ERROR: No EEG files found!")
        return
    
    first_file = eeg_files[0]
    print(f"Testing with file: {os.path.basename(first_file)}")
    
    # Load raw data
    try:
        raw_data = np.load(first_file, allow_pickle=True)
        print(f"Raw data keys: {list(raw_data.keys())}")
        
        if 'eeg' in raw_data:
            eeg_data = raw_data['eeg']
            print(f"Raw EEG shape: {eeg_data.shape}")
            print(f"Raw EEG channels: {eeg_data.shape[0]}")
        elif 'data' in raw_data:
            eeg_data = raw_data['data']
            print(f"Raw EEG shape: {eeg_data.shape}")
            print(f"Raw EEG channels: {eeg_data.shape[0]}")
        
        if 'ch_names' in raw_data:
            ch_names = raw_data['ch_names']
            print(f"Channel names: {len(ch_names)}")
            print(f"First 5 channel names: {ch_names[:5]}")
        
        if 'sfreq' in raw_data:
            sfreq = raw_data['sfreq']
            print(f"Sampling frequency: {sfreq}")
            
    except Exception as e:
        print(f"ERROR: Failed to load raw data: {e}")
        return
    
    # Load processed data
    try:
        slice_obj = load_single_slice(first_file)
        print(f"\nProcessed slice shape: {slice_obj.data.shape}")
        print(f"Processed channels: {slice_obj.data.shape[0]}")
        
        if slice_obj.ch_names:
            print(f"Processed channel names: {len(slice_obj.ch_names)}")
            print(f"First 5 processed channel names: {slice_obj.ch_names[:5]}")
        
    except Exception as e:
        print(f"ERROR: Failed to load processed data: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_eeg_channels()
