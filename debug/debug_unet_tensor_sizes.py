#!/usr/bin/env python3
"""
Debug script to analyze UNet tensor size mismatch
"""

import os
import sys
# Add parent directory to path to access src module
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

import torch
from src.training.trainer import EEGfMRIDataset
from src.utils.data_loader import find_slice_files
from src.models.main_model import CherryFusionNet

def debug_unet_tensor_sizes():
    print("Debugging UNet tensor size mismatch...")
    
    eeg_dir = "data/EEG"
    fmri_dir = "data/fMRI"
    
    if not os.path.exists(eeg_dir) or not os.path.exists(fmri_dir):
        print("ERROR: Data directories not found!")
        return
    
    # Get sample files
    eeg_files = find_slice_files(eeg_dir)[:5]  # Use first 5 files
    fmri_files = [f.replace('EEG', 'fMRI').replace('.npz', '.npy') for f in eeg_files]
    
    print(f"EEG files: {len(eeg_files)}")
    print(f"fMRI files: {len(fmri_files)}")
    
    # Create dataset
    try:
        dataset = EEGfMRIDataset(eeg_files, fmri_files)
        print(f"Dataset created successfully: {len(dataset)} samples")
    except Exception as e:
        print(f"ERROR: Dataset creation failed: {e}")
        return
    
    # Test first sample
    try:
        print("\nTesting first sample...")
        sample = dataset[0]
        
        chan_x = sample['chan_x'].unsqueeze(0)  # Add batch dimension
        time_x = sample['time_x'].unsqueeze(0)  # Add batch dimension
        freq_x = sample['freq_x'].unsqueeze(0)  # Add batch dimension
        fmri_y = sample['fmri_y'].unsqueeze(0)  # Add batch dimension
        
        print(f"Input shapes:")
        print(f"  chan_x: {chan_x.shape}")
        print(f"  time_x: {time_x.shape}")
        print(f"  freq_x: {freq_x.shape}")
        print(f"  fmri_y: {fmri_y.shape}")
        
        # Create model
        print("\nCreating model...")
        model = CherryFusionNet(
            c_channels=64,
            hidden_dim=64,
            fmri_channels=30,
            use_channel_compressor=True,
            compressor_target_shape=[128, 8, 8]
        )
        
        print("Model created successfully")
        
        # Test forward pass step by step
        print("\nTesting forward pass...")
        
        # Test extractor
        print("Testing extractor...")
        feats = model.extractor(chan_x, time_x, freq_x)
        print(f"Extractor output keys: {list(feats.keys())}")
        for key, value in feats.items():
            print(f"  {key}: {value.shape}")
        
        # Test fusion
        print("Testing fusion...")
        fused_2d = model.fusion(feats)
        print(f"Fusion output: {fused_2d.shape}")
        
        # Test channel compressor
        print("Testing channel compressor...")
        bottleneck_info, aux_loss = model.channel_compressor(fused_2d)
        print(f"Channel compressor output: {bottleneck_info.shape}")
        print(f"Aux loss: {aux_loss}")
        
        # Test decoder (this is where the error occurs)
        print("Testing decoder...")
        try:
            out = model.decoder(fused_2d, bottleneck_info)
            print(f"Decoder output: {out.shape}")
            print("SUCCESS: Forward pass completed!")
        except Exception as e:
            print(f"ERROR in decoder: {e}")
            print("This is where the UNet tensor size mismatch occurs")
            
            # Analyze the shapes more carefully
            print(f"\nDetailed analysis:")
            print(f"  fused_2d shape: {fused_2d.shape}")
            print(f"  bottleneck_info shape: {bottleneck_info.shape}")
            
            # Check UNet configuration
            print(f"\nUNet configuration:")
            print(f"  in_channels: {model.decoder.unet.in_channels}")
            print(f"  out_channels: {model.decoder.unet.out_channels}")
            print(f"  block_out_channels: {model.decoder.unet.block_out_channels}")
            
    except Exception as e:
        print(f"ERROR: Sample processing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_unet_tensor_sizes()
