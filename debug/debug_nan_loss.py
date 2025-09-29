#!/usr/bin/env python3
"""
Debug script to analyze NaN loss issue
"""

import os
import sys
# Add parent directory to path to access src module
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

import torch
import numpy as np
from src.training.trainer import EEGfMRIDataset
from src.utils.data_loader import find_slice_files
from src.models.main_model import CherryFusionNet

def debug_nan_loss():
    print("Debugging NaN loss issue...")
    
    eeg_dir = "data/EEG"
    fmri_dir = "data/fMRI"
    
    if not os.path.exists(eeg_dir) or not os.path.exists(fmri_dir):
        print("ERROR: Data directories not found!")
        return
    
    # Get sample files
    eeg_files = find_slice_files(eeg_dir)[:3]  # Use first 3 files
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
        
        # Check for NaN/inf values in inputs
        print(f"\nInput data analysis:")
        print(f"  chan_x - NaN: {torch.isnan(chan_x).sum()}, Inf: {torch.isinf(chan_x).sum()}")
        print(f"  time_x - NaN: {torch.isnan(time_x).sum()}, Inf: {torch.isinf(time_x).sum()}")
        print(f"  freq_x - NaN: {torch.isnan(freq_x).sum()}, Inf: {torch.isinf(freq_x).sum()}")
        print(f"  fmri_y - NaN: {torch.isnan(fmri_y).sum()}, Inf: {torch.isinf(fmri_y).sum()}")
        
        print(f"\nInput data ranges:")
        print(f"  chan_x - min: {chan_x.min():.6f}, max: {chan_x.max():.6f}")
        print(f"  time_x - min: {time_x.min():.6f}, max: {time_x.max():.6f}")
        print(f"  freq_x - min: {freq_x.min():.6f}, max: {freq_x.max():.6f}")
        print(f"  fmri_y - min: {fmri_y.min():.6f}, max: {fmri_y.max():.6f}")
        
        # Create model
        print("\nCreating model...")
        model = CherryFusionNet(
            c_channels=64,
            hidden_dim=64,
            fmri_channels=64,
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
            print(f"  {key}: {value.shape}, NaN: {torch.isnan(value).sum()}, Inf: {torch.isinf(value).sum()}")
            print(f"    Range: min={value.min():.6f}, max={value.max():.6f}")
        
        # Test fusion
        print("Testing fusion...")
        fused_2d = model.fusion(feats)
        print(f"Fusion output: {fused_2d.shape}")
        print(f"  NaN: {torch.isnan(fused_2d).sum()}, Inf: {torch.isinf(fused_2d).sum()}")
        print(f"  Range: min={fused_2d.min():.6f}, max={fused_2d.max():.6f}")
        
        # Test channel compressor
        print("Testing channel compressor...")
        bottleneck_info, aux_loss = model.channel_compressor(fused_2d)
        print(f"Channel compressor output: {bottleneck_info.shape}")
        print(f"  NaN: {torch.isnan(bottleneck_info).sum()}, Inf: {torch.isinf(bottleneck_info).sum()}")
        print(f"  Range: min={bottleneck_info.min():.6f}, max={bottleneck_info.max():.6f}")
        print(f"Aux loss: {aux_loss}")
        
        # Test decoder
        print("Testing decoder...")
        try:
            out = model.decoder(fused_2d, bottleneck_info)
            print(f"Decoder output: {out.shape}")
            print(f"  NaN: {torch.isnan(out).sum()}, Inf: {torch.isinf(out).sum()}")
            print(f"  Range: min={out.min():.6f}, max={out.max():.6f}")
            print("SUCCESS: Forward pass completed!")
            
            # Test loss calculation
            print("\nTesting loss calculation...")
            from src.training.loss import BalancedSSIM_MSELoss
            criterion = BalancedSSIM_MSELoss(lambda1=0.5, lambda2=0.5)
            
            loss = criterion(out, fmri_y)
            print(f"Loss: {loss}")
            print(f"  NaN: {torch.isnan(loss)}, Inf: {torch.isinf(loss)}")
            
            if torch.isnan(loss) or torch.isinf(loss):
                print("ERROR: Loss is NaN or Inf!")
                print("This indicates a numerical stability issue.")
                
                # Check individual loss components
                print("\nAnalyzing loss components...")
                try:
                    # Try to access individual loss components if possible
                    print("Loss components analysis not available in current loss implementation")
                except Exception as e:
                    print(f"Could not analyze loss components: {e}")
            else:
                print("Loss calculation successful!")
                
        except Exception as e:
            print(f"ERROR in decoder: {e}")
            import traceback
            traceback.print_exc()
            
    except Exception as e:
        print(f"ERROR: Sample processing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_nan_loss()
