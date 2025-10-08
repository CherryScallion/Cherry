#!/usr/bin/env python3
"""
Simplified training script for Cherry Fusion Net - No user interaction.
This script implements all train.py functionality with default parameters.
"""

import os
import sys
import glob
import argparse
import yaml
import subprocess

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.data_loader import find_slice_files

# =============================================================================
# CONFIGURATION LOADING
# =============================================================================
def load_config(config_path="configs/config.yaml"):
    """Load configuration from YAML file."""
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Construct absolute path to config file
    abs_config_path = os.path.join(script_dir, config_path)
    
    try:
        with open(abs_config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"❌ Config file not found: {abs_config_path}")
        return None
    except yaml.YAMLError as e:
        print(f"❌ Error parsing config file: {e}")
        return None

# Load configuration
CONFIG = load_config()
if CONFIG is None:
    print("❌ Failed to load configuration. Using default values.")
    sys.exit(1)

# Extract parameters from config
EPOCHS = CONFIG['training']['num_epochs']
BATCH_SIZE = CONFIG['training']['batch_size']
LEARNING_RATE = CONFIG['training']['learning_rate']
LAMBDA1 = CONFIG['training']['lambda1']
LAMBDA2 = CONFIG['training']['lambda2']
MAX_SAMPLES = CONFIG['training'].get('max_samples', None)
NUM_WORKERS = CONFIG['training']['num_workers']
EARLY_STOPPING_PATIENCE = CONFIG['training']['early_stopping_patience']

# Model parameters
EEG_CHANNELS = CONFIG['model']['eeg_channels']
HIDDEN_DIM = CONFIG['model']['hidden_dim']
FMRI_CHANNELS = CONFIG['model']['fmri_channels']

# =============================================================================

def get_data_files():
    """Get EEG and fMRI file lists."""
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    eeg_dir = os.path.join(script_dir, "data", "EEG")
    fmri_dir = os.path.join(script_dir, "data", "fMRI")
    
    print(f"Debug: Checking directories...")
    print(f"Current working directory: {os.getcwd()}")
    print(f"EEG dir: {eeg_dir}")
    print(f"EEG dir absolute: {os.path.abspath(eeg_dir)}")
    print(f"EEG dir exists: {os.path.exists(eeg_dir)}")
    
    if not os.path.exists(eeg_dir):
        print(f"ERROR: EEG directory not found: {eeg_dir}")
        return [], []
    
    print(f"fMRI dir: {fmri_dir}")
    print(f"fMRI dir absolute: {os.path.abspath(fmri_dir)}")
    print(f"fMRI dir exists: {os.path.exists(fmri_dir)}")
    
    if not os.path.exists(fmri_dir):
        print(f"ERROR: fMRI directory not found: {fmri_dir}")
        return [], []
    
    # Get EEG files
    print(f"Debug: Calling find_slice_files...")
    eeg_files = find_slice_files(eeg_dir)
    print(f"Found {len(eeg_files)} EEG files")
    
    if len(eeg_files) > 0:
        print(f"First 3 EEG files:")
        for i, f in enumerate(eeg_files[:3]):
            print(f"  {i+1}. {f}")
    
    # Get corresponding fMRI files
    fmri_files = []
    for eeg_file in eeg_files:
        fmri_file = eeg_file.replace('EEG', 'fMRI').replace('.npz', '.npy')
        if os.path.exists(fmri_file):
            fmri_files.append(fmri_file)
        else:
            print(f"WARNING: Missing fMRI file: {fmri_file}")
    
    print(f"Found {len(fmri_files)} fMRI files")
    
    return eeg_files, fmri_files

def main():
    print("Cherry Fusion Net Training (Simple Mode)")
    print("=" * 60)
    
    # Display current training parameters
    print("TRAINING PARAMETERS:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Loss Weights: lambda1={LAMBDA1}, lambda2={LAMBDA2}")
    print(f"  Max Samples: {MAX_SAMPLES if MAX_SAMPLES else 'All'}")
    print(f"  Workers: {NUM_WORKERS}")
    print(f"  Early Stopping Patience: {EARLY_STOPPING_PATIENCE}")
    print(f"  EEG Channels: {EEG_CHANNELS}")
    print(f"  Hidden Dim: {HIDDEN_DIM}")
    print(f"  fMRI Channels: {FMRI_CHANNELS}")
    
    # Use default model name
    model_name = "simple_model"
    print(f"\nUsing default model name: {model_name}")
    
    # Get script directory for subprocess execution
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Get data files
    print("\nLoading data files...")
    eeg_files, fmri_files = get_data_files()
    
    if len(eeg_files) == 0:
        print("ERROR: No EEG files found!")
        return 1
    
    if len(fmri_files) == 0:
        print("ERROR: No fMRI files found!")
        return 1
    
    # Limit samples if requested
    if MAX_SAMPLES:
        eeg_files = eeg_files[:MAX_SAMPLES]
        fmri_files = fmri_files[:MAX_SAMPLES]
        print(f"Using {len(eeg_files)} samples (limited by MAX_SAMPLES)")
    
    # Create file lists for training - use absolute paths for robustness
    eeg_list_file = os.path.join(script_dir, "eeg_files.txt")
    fmri_list_file = os.path.join(script_dir, "fmri_files.txt")
    
    with open(eeg_list_file, 'w', encoding='utf-8') as f:
        for file in eeg_files:
            f.write(file + '\n')
    
    with open(fmri_list_file, 'w', encoding='utf-8') as f:
        for file in fmri_files:
            f.write(file + '\n')
    
    print(f"Created file lists: {eeg_list_file}, {fmri_list_file}")
    
    # Determine save path - use absolute path for robustness
    pre_dir = os.path.join(script_dir, "pre")
    os.makedirs(pre_dir, exist_ok=True)
    save_path = os.path.join(pre_dir, f"{model_name}.pth")
    
    # Build training command - use absolute path to ensure src module is found
    python_exe = sys.executable
    cmd = [
        python_exe, "-m", "src.training.trainer",
        "--eeg_list", eeg_list_file,
        "--fmri_list", fmri_list_file,
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH_SIZE),
        "--lr", str(LEARNING_RATE),
        "--lambda1", str(LAMBDA1),
        "--lambda2", str(LAMBDA2),
        "--num_workers", str(NUM_WORKERS),
        "--eeg_channels", str(EEG_CHANNELS),
        "--hidden_dim", str(HIDDEN_DIM),
        "--fmri_channels", str(FMRI_CHANNELS),
        "--device", "cuda", 
        "--save", save_path
    ]
    
    # Removed channel compressor related arguments as they're no longer used
    
    print(f"\nTraining Configuration:")
    print(f"  Model: {model_name} (new)")
    print(f"  Save Path: {save_path}")
    print(f"  EEG Files: {len(eeg_files)}")
    print(f"  fMRI Files: {len(fmri_files)}")
    print(f"  Command: {' '.join(cmd)}")
    print("\n" + "=" * 60)
    
    # Execute training - run from the script directory to ensure src module is found
    try:
        print("Starting training...")
        result = subprocess.run(cmd, check=True, cwd=script_dir)
        print("Training completed successfully!")
        print(f"Model saved to: {save_path}")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"Training failed with exit code {e.returncode}")
        return e.returncode
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        return 1
    finally:
        # Clean up temporary files
        for temp_file in [eeg_list_file, fmri_list_file]:
            if os.path.exists(temp_file):
                os.remove(temp_file)

if __name__ == "__main__":
    sys.exit(main())
