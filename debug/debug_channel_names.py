#!/usr/bin/env python3
"""
Debug script to investigate channel name differences between slices
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.data_loader import load_5slice_sequence, find_slice_files
import numpy as np

def debug_channel_names():
    print("Investigating channel name differences between slices...")
    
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
        
        # Collect all channel names from all slices
        all_channel_names = []
        slice_channel_names = []
        
        for i, slice_obj in enumerate(sequence_slices):
            if slice_obj.ch_names:
                slice_channel_names.append(set(slice_obj.ch_names))
                all_channel_names.extend(slice_obj.ch_names)
                print(f"\nSlice {i} ({len(slice_obj.ch_names)} channels):")
                print(f"  First 10: {slice_obj.ch_names[:10]}")
                print(f"  Last 10: {slice_obj.ch_names[-10:]}")
            else:
                print(f"\nSlice {i}: No channel names")
        
        # Find common channels
        if slice_channel_names:
            common_channels = set.intersection(*slice_channel_names)
            print(f"\nCommon channels across all slices: {len(common_channels)}")
            print(f"Common channels: {sorted(list(common_channels))}")
            
            # Find unique channels in each slice
            for i, slice_channels in enumerate(slice_channel_names):
                unique_channels = slice_channels - common_channels
                print(f"\nSlice {i} unique channels ({len(unique_channels)}): {sorted(list(unique_channels))}")
            
            # Find channels that appear in some but not all slices
            all_unique_channels = set(all_channel_names) - common_channels
            print(f"\nAll unique channels (not in all slices): {len(all_unique_channels)}")
            print(f"Unique channels: {sorted(list(all_unique_channels))}")
            
            # Check if there's a pattern
            print(f"\nChannel count analysis:")
            for i, slice_channels in enumerate(slice_channel_names):
                print(f"  Slice {i}: {len(slice_channels)} channels")
                print(f"    Common: {len(slice_channels & common_channels)}")
                print(f"    Unique: {len(slice_channels - common_channels)}")
                
    except Exception as e:
        print(f"ERROR: Failed to load 5-slice sequence: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_channel_names()
