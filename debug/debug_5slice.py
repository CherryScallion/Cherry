#!/usr/bin/env python3
"""
Debug script to check 5-slice sequence loading logic
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.data_loader import find_slice_files, load_5slice_sequence, _extract_slice_index, _get_5slice_indices

def debug_5slice_logic():
    print("Debugging 5-slice sequence loading logic...")
    
    eeg_dir = "data/EEG"
    if not os.path.exists(eeg_dir):
        print(f"ERROR: EEG directory not found: {eeg_dir}")
        return
    
    # Get all files
    all_files = find_slice_files(eeg_dir)
    print(f"Total files found: {len(all_files)}")
    
    if len(all_files) == 0:
        print("No files found!")
        return
    
    # Test first few files
    test_files = all_files[:10]
    print(f"\nTesting first {len(test_files)} files:")
    
    for i, file_path in enumerate(test_files):
        print(f"\n--- File {i+1}: {os.path.basename(file_path)} ---")
        
        # Extract slice index
        slice_idx = _extract_slice_index(file_path)
        print(f"Extracted slice index: {slice_idx}")
        
        # Get 5-slice indices
        indices = _get_5slice_indices(slice_idx, len(all_files))
        print(f"5-slice indices: {indices}")
        print(f"Number of indices: {len(indices)}")
        
        # Check if current index is in the result
        if slice_idx in indices:
            print(f"OK: Current index {slice_idx} is in the sequence")
        else:
            print(f"ERROR: Current index {slice_idx} is NOT in the sequence!")
        
        # Test actual loading
        try:
            sequence_slices = load_5slice_sequence(file_path, eeg_dir)
            print(f"Loaded sequence slices: {len(sequence_slices)}")
            
            if len(sequence_slices) == 5:
                print("OK: Correct number of slices loaded")
            else:
                print(f"ERROR: Wrong number of slices: {len(sequence_slices)}")
                
        except Exception as e:
            print(f"ERROR: Error loading sequence: {e}")
        
        # Only test first 3 files to avoid too much output
        if i >= 2:
            print(f"\n... (testing only first 3 files)")
            break

if __name__ == "__main__":
    debug_5slice_logic()
