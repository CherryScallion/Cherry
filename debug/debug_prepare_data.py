#!/usr/bin/env python3
"""
Debug script to check prepare_training_data function
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.data_loader import prepare_training_data, find_slice_files

def debug_prepare_training_data():
    print("Debugging prepare_training_data function...")
    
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
    
    # Test prepare_training_data
    try:
        data = prepare_training_data([first_file], eeg_dir)
        print(f"Data keys: {list(data.keys())}")
        
        current_slices = data['current_slices']
        sequence_slices = data['sequence_slices']
        
        print(f"Current slices count: {len(current_slices)}")
        print(f"Sequence slices count: {len(sequence_slices)}")
        
        if len(sequence_slices) > 0:
            first_sequence = sequence_slices[0]
            print(f"First sequence length: {len(first_sequence)}")
            print(f"First sequence type: {type(first_sequence)}")
            
            if len(first_sequence) == 5:
                print("OK: First sequence has 5 slices")
            else:
                print(f"ERROR: First sequence has {len(first_sequence)} slices, expected 5")
                
                # Debug each slice
                for i, slice_obj in enumerate(first_sequence):
                    print(f"  Slice {i}: {type(slice_obj)}")
                    if hasattr(slice_obj, 'slice_id'):
                        print(f"    ID: {slice_obj.slice_id}")
        else:
            print("ERROR: No sequence slices found!")
            
    except Exception as e:
        print(f"ERROR: prepare_training_data failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_prepare_training_data()
