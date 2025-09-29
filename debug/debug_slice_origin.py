#!/usr/bin/env python3
"""
Debug script to investigate why different slices have different channel counts
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.data_loader import load_5slice_sequence, find_slice_files, _extract_slice_index, _get_5slice_indices
import numpy as np

def debug_slice_origin():
    print("Investigating slice origin and channel differences...")
    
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
    
    # Extract slice index and get 5-slice indices
    slice_idx = _extract_slice_index(first_file)
    indices = _get_5slice_indices(slice_idx, len(eeg_files))
    
    print(f"Current slice index: {slice_idx}")
    print(f"5-slice indices: {indices}")
    
    # Check the actual files being loaded
    print(f"\nActual files being loaded:")
    for i, idx in enumerate(indices):
        if idx < len(eeg_files):
            file_path = eeg_files[idx]
            filename = os.path.basename(file_path)
            print(f"  Slice {i}: {filename} (index {idx})")
            
            # Load raw data to check channel count
            try:
                raw_data = np.load(file_path, allow_pickle=True)
                if 'data' in raw_data:
                    data_shape = raw_data['data'].shape
                    print(f"    Raw shape: {data_shape}")
                    print(f"    Channels: {data_shape[0]}")
                if 'ch_names' in raw_data:
                    ch_names = raw_data['ch_names']
                    print(f"    Channel names: {len(ch_names)}")
                    print(f"    First 5 names: {ch_names[:5]}")
            except Exception as e:
                print(f"    ERROR loading raw data: {e}")
        else:
            print(f"  Slice {i}: Index {idx} out of range (max: {len(eeg_files)-1})")
    
    # Check if files are from the same subject/session
    print(f"\nChecking file naming patterns:")
    for i, idx in enumerate(indices[:3]):  # Check first 3 files
        if idx < len(eeg_files):
            filename = os.path.basename(eeg_files[idx])
            print(f"  File {i}: {filename}")
            
            # Parse filename to understand structure
            if '_slice-' in filename:
                parts = filename.split('_slice-')[0]
                print(f"    Subject/session: {parts}")
    
    # Load 5-slice sequence and check each slice
    print(f"\nLoading 5-slice sequence...")
    try:
        sequence_slices = load_5slice_sequence(first_file, eeg_dir)
        print(f"Loaded {len(sequence_slices)} slices")
        
        for i, slice_obj in enumerate(sequence_slices):
            print(f"\nSlice {i}:")
            print(f"  Shape: {slice_obj.data.shape}")
            print(f"  Channels: {slice_obj.data.shape[0]}")
            if slice_obj.ch_names:
                print(f"  Channel names: {len(slice_obj.ch_names)}")
                print(f"  First 5 names: {slice_obj.ch_names[:5]}")
                print(f"  Last 5 names: {slice_obj.ch_names[-5:]}")
            else:
                print(f"  No channel names")
                
    except Exception as e:
        print(f"ERROR: Failed to load 5-slice sequence: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_slice_origin()
