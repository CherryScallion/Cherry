"""
Simple runner to execute a forward pass through the model.

It first tries the full CherryFusionNet (may require scipy/diffusers).
If that import fails due to optional deps, it falls back to a simplified
forward path so you can still validate end-to-end shapes quickly.
"""

import os
import sys
import traceback
import yaml


def load_config(config_path="configs/config.yaml"):
    """Load configuration from YAML file."""
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up to project root (src -> project root)
    project_root = os.path.dirname(script_dir)
    # Construct absolute path to config file
    abs_config_path = os.path.join(project_root, config_path)
    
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


def run_full_forward():
    # Load configuration
    config = load_config()
    if config is None:
        print("❌ Failed to load configuration. Using default values.")
        config = {}
    
    # Extract model parameters from config
    model_config = config.get('model', {})
    eeg_channels = model_config.get('eeg_channels', 64)
    hidden_dim = model_config.get('hidden_dim', 64)
    fmri_channels = model_config.get('fmri_channels', 30)
    # Removed channel compressor parameters as it's no longer used
    
    # Try to import the main model and use its built-in smoke_forward
    from models.main_model import CherryFusionNet
    import torch
    
    # Create model with config parameters
    model = CherryFusionNet(
        c_channels=eeg_channels,
        hidden_dim=hidden_dim,
        fmri_channels=fmri_channels
    )
    
    # Generate dummy tensors with config-based shapes
    B = 1
    time_x = torch.randn(B, eeg_channels, 250)
    chan_x = torch.randn(B, eeg_channels, 500)
    freq_x = torch.randn(B, eeg_channels, 32, 16)
    
    model.eval()
    with torch.no_grad():
        y = model(time_x, chan_x, freq_x)
    
    print("✓ Full CherryFusionNet forward OK:", tuple(y.shape))
    print(f"✓ Model parameters: EEG={eeg_channels}, Hidden={hidden_dim}, fMRI={fmri_channels}")


def run_fallback_forward():
    # Fallback: use the simplified test that avoids heavy deps
    # Add project root so we can import the fallback runner
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, project_root)
    from test_final import test_model  # type: ignore
    y = test_model()
    print("✓ Fallback forward OK:", tuple(y.shape))


if __name__ == "__main__":
    try:
        run_full_forward()
    except Exception as e:
        print("! Full model forward failed, using fallback. Reason:")
        print(repr(e))
        traceback.print_exc()
        print("\n--- Running fallback forward ---")
        run_fallback_forward()