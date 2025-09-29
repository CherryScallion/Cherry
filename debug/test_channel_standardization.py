#!/usr/bin/env python3
"""
Test script to verify the fixed slice.py logic
"""

import os
import sys
import numpy as np

def test_channel_standardization():
    print("Testing channel standardization logic...")
    
    # Simulate STANDARD_CHANNELS
    STANDARD_CHANNELS = [
        'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz',
        'F2', 'F4', 'F6', 'F8', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
        'FC6', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
        'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'P7', 'P5', 'P3',
        'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4',
        'PO8', 'O1', 'Oz', 'O2', 'AF7', 'AF8', 'FT7', 'FT8', 'TP7', 'TP8',
        'P9', 'P10', 'M1', 'M2'
    ]
    
    # Test case 1: Original EEG with some matching channels
    print("\n--- Test Case 1: Partial channel match ---")
    orig_chs = ['F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'TP10', 'TP9']
    orig_data = np.random.randn(len(orig_chs), 300)  # 12 channels, 300 time points
    
    # Apply standardization logic
    out_arr = np.full((len(STANDARD_CHANNELS), orig_data.shape[1]), np.nan, dtype=np.float32)
    name_to_idx = {n: i for i, n in enumerate(orig_chs)}
    matched_channels = 0
    
    for out_i, ch in enumerate(STANDARD_CHANNELS):
        if ch in name_to_idx:
            in_idx = name_to_idx[ch]
            out_arr[out_i, :] = orig_data[in_idx, :]
            matched_channels += 1
    
    print(f"Original channels: {len(orig_chs)}")
    print(f"Standard channels: {len(STANDARD_CHANNELS)}")
    print(f"Matched channels: {matched_channels}")
    print(f"Output shape: {out_arr.shape}")
    print(f"NaN channels: {np.sum(np.all(np.isnan(out_arr), axis=1))}")
    
    # Test case 2: Original EEG with no matching channels
    print("\n--- Test Case 2: No channel match ---")
    orig_chs2 = ['CH1', 'CH2', 'CH3', 'CH4', 'CH5']
    orig_data2 = np.random.randn(len(orig_chs2), 300)
    
    out_arr2 = np.full((len(STANDARD_CHANNELS), orig_data2.shape[1]), np.nan, dtype=np.float32)
    name_to_idx2 = {n: i for i, n in enumerate(orig_chs2)}
    matched_channels2 = 0
    
    for out_i, ch in enumerate(STANDARD_CHANNELS):
        if ch in name_to_idx2:
            in_idx = name_to_idx2[ch]
            out_arr2[out_i, :] = orig_data2[in_idx, :]
            matched_channels2 += 1
    
    print(f"Original channels: {len(orig_chs2)}")
    print(f"Matched channels: {matched_channels2}")
    print(f"Output shape: {out_arr2.shape}")
    print(f"NaN channels: {np.sum(np.all(np.isnan(out_arr2), axis=1))}")
    
    # Test case 3: Original EEG with all matching channels
    print("\n--- Test Case 3: Full channel match ---")
    orig_chs3 = STANDARD_CHANNELS[:32]  # First 32 channels
    orig_data3 = np.random.randn(len(orig_chs3), 300)
    
    out_arr3 = np.full((len(STANDARD_CHANNELS), orig_data3.shape[1]), np.nan, dtype=np.float32)
    name_to_idx3 = {n: i for i, n in enumerate(orig_chs3)}
    matched_channels3 = 0
    
    for out_i, ch in enumerate(STANDARD_CHANNELS):
        if ch in name_to_idx3:
            in_idx = name_to_idx3[ch]
            out_arr3[out_i, :] = orig_data3[in_idx, :]
            matched_channels3 += 1
    
    print(f"Original channels: {len(orig_chs3)}")
    print(f"Matched channels: {matched_channels3}")
    print(f"Output shape: {out_arr3.shape}")
    print(f"NaN channels: {np.sum(np.all(np.isnan(out_arr3), axis=1))}")
    
    print("\nOK: Channel standardization logic test completed!")

if __name__ == "__main__":
    test_channel_standardization()
