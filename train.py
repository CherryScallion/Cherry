#!/usr/bin/env python3
"""
Training launcher script for Cherry Fusion Net.
"""

import os
import sys
import glob
import argparse
import yaml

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
        print(f"Config file not found: {abs_config_path}")
        return None
    except yaml.YAMLError as e:
        print(f"Error parsing config file: {e}")
        return None

# Load configuration
CONFIG = load_config()
if CONFIG is None:
    print("Failed to load configuration. Using default values.")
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
    """Get EEG and fMRI file lists.
    
    Supports both:
    - NPZ/NPY format: individual slice files in data/EEG/ and data/fMRI/
    - H5 format: subject-level files in H5/ directory
    """
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    h5_dir = os.path.join(script_dir, "H5")
    eeg_dir = os.path.join(script_dir, "data", "EEG")
    fmri_dir = os.path.join(script_dir, "data", "fMRI")
    
    # First try H5 directory (preferred format)
    if os.path.exists(h5_dir):
        print(f"Found H5 directory: {h5_dir}")
        h5_files = sorted(glob.glob(os.path.join(h5_dir, "*.h5")))
        if h5_files:
            print(f"Found {len(h5_files)} H5 files")
            print(f"First 3 H5 files:")
            for i, f in enumerate(h5_files[:3]):
                print(f"  {i+1}. {f}")
            # For H5 files, EEG and fMRI are in the same file
            return h5_files, h5_files  # Return same list for both (Dataset will handle it)
    
    # Fallback to NPZ/NPY format
    print(f"Checking NPZ/NPY directories...")
    print(f"EEG dir: {eeg_dir}")
    print(f"fMRI dir: {fmri_dir}")
    
    if not os.path.exists(eeg_dir):
        print(f"EEG directory not found: {eeg_dir}")
        return [], []
    
    if not os.path.exists(fmri_dir):
        print(f"fMRI directory not found: {fmri_dir}")
        return [], []
    
    # Get EEG files
    print(f"Calling find_slice_files...")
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
            print(f"Missing fMRI file: {fmri_file}")
    
    print(f"Found {len(fmri_files)} fMRI files")
    
    return eeg_files, fmri_files

def get_existing_models(script_dir):
    """Get list of existing models in pre/ directory."""
    pre_dir = os.path.join(script_dir, "pre")
    if not os.path.exists(pre_dir):
        return []
    
    # Look for .pth files
    model_files = glob.glob(os.path.join(pre_dir, "*.pth"))
    model_names = [os.path.basename(f).replace('.pth', '') for f in model_files]
    return sorted(model_names)

def select_existing_model(script_dir):
    """Let user select from existing models."""
    models = get_existing_models(script_dir)
    
    if not models:
        print("No existing models found in pre/ directory")
        return None
    
    print(f"\nFound {len(models)} existing models:")
    for i, model in enumerate(models, 1):
        print(f"  {i}. {model}")
    
    while True:
        try:
            choice = input(f"\nSelect model (1-{len(models)}): ").strip()
            if not choice:
                return None
            
            idx = int(choice) - 1
            if 0 <= idx < len(models):
                selected_model = models[idx]
                print(f"Selected model: {selected_model}")
                return selected_model
            else:
                print(f"Invalid choice. Please enter a number between 1 and {len(models)}")
        except ValueError:
            print("Invalid input. Please enter a number.")
        except KeyboardInterrupt:
            print("\nCancelled by user")
            return None

def get_model_choice(script_dir):
    """Ask user whether to use existing model or create new one."""
    print("\nMODEL SELECTION")
    
    while True:
        choice = input("Do you want to use an existing trained model? (y/n): ").strip().lower()
        
        if choice in ['y', 'yes']:
            # Use existing model
            selected_model = select_existing_model(script_dir)
            if selected_model:
                return selected_model, True  # (model_name, is_existing)
            else:
                print("No model selected. Creating new model instead.")
                break
        elif choice in ['n', 'no']:
            # Create new model
            break
        else:
            print("Please enter 'y' or 'n'")
    
    # Create new model
    import sys
    if sys.stdin.isatty():
        # Interactive mode
        while True:
            model_name = input("Enter name for the new model: ").strip()
            if model_name:
                # Remove invalid characters
                model_name = "".join(c for c in model_name if c.isalnum() or c in "_-")
                if model_name:
                    print(f"New model name: {model_name}")
                    return model_name, False  # (model_name, is_existing)
            print("Please enter a valid model name")
    else:
        # Non-interactive mode - use default name
        model_name = "optimized_model"
        print(f"Using default model name: {model_name}")
        return model_name, False

def main():
    print("Cherry Fusion Net Training Launcher")
    print("=" * 60)
    
    # Display current training parameters
    print("CURRENT TRAINING PARAMETERS:")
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
    
    # Get script directory for subprocess execution
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Get model choice
    model_name, is_existing = get_model_choice(script_dir)
    
    # Get data files
    print("\nLoading data files...")
    eeg_files, fmri_files = get_data_files()
    
    if len(eeg_files) == 0:
        print("No EEG files found!")
        return 1
    
    if len(fmri_files) == 0:
        print("No fMRI files found!")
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
    
    # Add model loading if using existing model
    if is_existing:
        cmd.extend(["--load", save_path])
    
    print(f"\nTraining Configuration:")
    print(f"  Model: {model_name} ({'existing' if is_existing else 'new'})")
    print(f"  Save Path: {save_path}")
    print(f"  EEG Files: {len(eeg_files)}")
    print(f"  fMRI Files: {len(fmri_files)}")
    print(f"  Command: {' '.join(cmd)}")
    print("\n" + "=" * 60)
    
    # Confirm before starting
    confirm = input("Start training? (y/n): ").strip().lower()
    if confirm not in ['y', 'yes']:
        print("Training cancelled by user")
        return 0
    
    # Execute training - run from the script directory to ensure src module is found
    import subprocess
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