#!/usr/bin/env python3
"""
Debug script to check if 5 slices have different channels
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.data_loader import load_5slice_sequence, find_slice_files

def debug_5slice_channels():
    print("Debugging 5-slice channel differences...")
    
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
    
    # Load 5-slice sequence
    try:
        sequence_slices = load_5slice_sequence(first_file, eeg_dir)
        print(f"Loaded {len(sequence_slices)} slices")
        
        # Check each slice
        for i, slice_obj in enumerate(sequence_slices):
            print(f"\nSlice {i}:")
            print(f"  Shape: {slice_obj.data.shape}")
            print(f"  Channels: {slice_obj.data.shape[0]}")
            if slice_obj.ch_names:
                print(f"  Channel names: {len(slice_obj.ch_names)}")
                print(f"  First 5 names: {slice_obj.ch_names[:5]}")
            else:
                print(f"  No channel names")
        
        # Check if all slices have same channel count
        channel_counts = [s.data.shape[0] for s in sequence_slices]
        print(f"\nChannel counts: {channel_counts}")
        
        if len(set(channel_counts)) == 1:
            print("OK: All slices have same channel count")
        else:
            print("ERROR: Slices have different channel counts!")
            
    except Exception as e:
        print(f"ERROR: Failed to load 5-slice sequence: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_5slice_channels()
