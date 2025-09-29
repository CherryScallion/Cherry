# Cherry Fusion Net - EEG-fMRI Fusion Network Project Documentation

## Project Overview

Cherry Fusion Net is a deep learning project for fusing electroencephalography (EEG) data with functional magnetic resonance imaging (fMRI) data. The project implements a multi-branch neural network architecture that extracts temporal, frequency, and channel domain features from EEG signals and generates fMRI images through cross-attention mechanisms and UNet decoders.

## Project Architecture

### Core Components

```
Cherry_Fusion_Net/
├── src/
│   ├── models/                 # Model definitions
│   │   ├── main_model.py      # Main model architecture
│   │   ├── channel_compressor.py # Channel compressor
│   │   ├── components/        # Model components
│   │   │   ├── branches.py   # Three branch networks
│   │   │   ├── cross_attention.py # Cross-attention
│   │   │   └── unet.py        # UNet decoder
│   │   └── eeg_preprocessor.py # EEG preprocessing
│   ├── training/              # Training related
│   │   ├── trainer.py        # Trainer
│   │   └── loss.py           # Loss functions
│   ├── utils/                 # Utility functions
│   │   ├── data_loader.py     # Data loader
│   │   └── __init__.py        # Module exports
│   └── run.py                # Main run script
├── data/                      # Data directory
│   ├── EEG/                  # EEG slice data
│   └── fMRI/                 # fMRI target data
├── configs/                   # Configuration files
│   └── config.yaml           # Main configuration
├── slice.py                   # Data slicing tool
└── PROJECT_README_EN.md       # This documentation
```

## Data Pipeline

### 1. Data Preprocessing Pipeline

**Input Data Format:**
- EEG data: `.npz` files containing `eeg` (channels, time), `sfreq`, `ch_names`
- fMRI data: `.npy` or `.npz` files with shape (channels, height, width)

**Preprocessing Steps:**
1. **Single Slice Loading**: For channel and frequency branches
2. **5-Slice Sequence Loading**: For time branch (current slice ±2)
3. **Feature Extraction**:
   - Channel features: `[C, 500]` - Channel domain features
   - Time features: `[C, 250]` - Temporal features (from 5-slice sequence)
   - Frequency features: `[C, F, T]` - Frequency domain feature maps

### 2. Model Architecture

**CherryFusionNet Main Model:**

```python
class CherryFusionNet(nn.Module):
    def __init__(self, c_channels=64, hidden_dim=64, fmri_channels=30):
        # Three branch extractor
        self.extractor = MultiBranchExtractor(c_chan=c_channels, hidden_dim=hidden_dim)
        
        # Cross-attention fusion
        self.fusion = cross_attention.ConvFusion(out_hw=64, mid_dim=hidden_dim*2, out_dim=hidden_dim)
        
        # Channel attention
        self.channel_attention = cross_attention.ChannelAttention(...)
        
        # Channel compressor (optional)
        self.channel_compressor = ChannelCompressorLite(...)
        
        # UNet decoder
        self.decoder = unet.CompatibleUNetPipeline(...)
```

**Three Branch Networks:**
- **TimeBranch**: Processes temporal features `[B, C, T] → [B, hidden, T]`
- **ChannelBranch**: Processes channel features `[B, C, T] → [B, hidden, T]`
- **FrequencyBranch**: Processes frequency features `[B, C, F, T] → [B, hidden, F, T]`

### 3. Data Loader Design

**Core Functions:**
- `load_single_slice(slice_path)`: Load single slice
- `load_5slice_sequence(current_slice_path, data_dir)`: Load 5-slice sequence
- `preprocess_slice(slice_data)`: Preprocess single slice
- `load_training_batch(slice_paths, data_dir)`: Training batch processing
- `load_for_inference(slice_path, data_dir)`: Inference loading

**5-Slice Logic:**
- Current slice index < 2: Use first 5 slices [0,1,2,3,4]
- Current slice index >= total-2: Use last 5 slices [n-5,n-4,n-3,n-2,n-1]
- Otherwise: Use current ±2 [idx-2,idx-1,idx,idx+1,idx+2]

## Key Features

### 1. Multi-Branch Feature Extraction
- **Time Branch**: Uses 5-slice sequence to capture temporal dynamics
- **Channel Branch**: Extracts inter-channel relationships
- **Frequency Branch**: Analyzes spectral features

### 2. Cross-Attention Fusion
- Uses ConvFusion module to fuse features from three branches
- Outputs 2D feature maps for UNet decoding

### 3. Channel Compressor (Optional)
- ChannelCompressorLite: Compresses channel embeddings into bottleneck features
- Supports OOM fallback mechanism
- Concatenates with UNet bottleneck features

### 4. UNet Decoder
- CompatibleUNetPipeline: Compatible UNet implementation
- Decodes fused features into fMRI images

## Usage

### Training

```python
# Using trainer.py
python src/training/trainer.py \
    --eeg_list data/EEG/file_list.txt \
    --fmri_list data/fMRI/file_list.txt \
    --epochs 100 \
    --batch_size 4 \
    --lr 1e-4
```

### Inference

```python
from src.models.main_model import CherryFusionNet
from src.utils.data_loader import load_for_inference

# Load model
model = CherryFusionNet(c_channels=64, hidden_dim=64, fmri_channels=30)
model.load_state_dict(torch.load('checkpoints/best.pth'))

# Load data
features = load_for_inference('data/EEG/slice_001.npz', 'data/EEG/')

# Inference
with torch.no_grad():
    output = model(
        features['time_features'].unsqueeze(0),
        features['channel_features'].unsqueeze(0),
        features['frequency_map_features'].unsqueeze(0)
    )
```

### Data Slicing

```python
# Using slice.py for data slicing
python slice.py --input_dir raw_data/ --output_dir data/ --slice_size 500
```

## Configuration Parameters

### Model Parameters
- `c_channels`: Number of EEG channels (default: 64)
- `hidden_dim`: Hidden layer dimension (default: 64)
- `fmri_channels`: Number of fMRI output channels (default: 30)
- `use_channel_compressor`: Whether to use channel compressor (default: True)

### Training Parameters
- `epochs`: Number of training epochs
- `batch_size`: Batch size
- `lr`: Learning rate
- `lambda1`, `lambda2`: Loss function weights

### Data Parameters
- `slice_size`: Slice size (default: 500)
- `sfreq`: Sampling frequency (default: 250Hz)

## Loss Function

Uses `BalancedSSIM_MSELoss`:
- SSIM loss: Maintains structural similarity
- MSE loss: Pixel-level reconstruction
- Balanced weights: λ1 * SSIM + λ2 * MSE

## File Naming Convention

### EEG Slice Files
- New format: `[dataset_name]_sub-[subject_id]_[file_idx]_[slice_idx].npz`
- Old format: `sub-[subject_id]_slice-[file_idx]-[slice_idx].npz`

### fMRI Target Files
- `.npy` or `.npz` format
- Shape: `(channels, height, width)`
- Value range: Normalized to [0,1]

## Dependencies

```python
torch >= 1.9.0
numpy >= 1.21.0
scipy >= 1.7.0
scikit-learn >= 1.0.0
matplotlib >= 3.4.0
pyyaml >= 5.4.0
```

## Project Status

- ✅ Data Loader: Refactored, supports single slice and 5-slice sequences
- ✅ Model Architecture: Multi-branch network + cross-attention + UNet
- ✅ Trainer: Supports batch processing and validation
- ✅ Channel Compressor: Optional enhancement module
- ✅ Data Preprocessing: EEG feature extraction
- 🔄 Continuous Optimization: Performance tuning and bug fixes

## Important Notes

1. **Memory Management**: 5-slice sequences increase memory usage, adjust batch_size accordingly
2. **Data Alignment**: Ensure EEG and fMRI data are temporally aligned
3. **File Paths**: Use absolute paths or ensure relative paths are correct
4. **GPU Memory**: Channel compressor may consume significant GPU memory, supports OOM fallback

## Extensibility

The project is designed with good extensibility:
- Easy to add new branch networks
- Supports different fusion strategies
- Can replace UNet decoder
- Supports multiple loss function combinations

## Technical Implementation Details

### Data Flow Architecture
```
Raw EEG → Slice Extraction → Feature Extraction → Multi-Branch Processing → Fusion → UNet → fMRI Output
```

### Memory Optimization
- Efficient 5-slice sequence loading
- OOM fallback mechanisms in channel compressor
- Batch processing optimization
- Gradient checkpointing support

### Error Handling
- Robust file path handling
- Graceful degradation on missing data
- Comprehensive logging system
- Validation checks throughout pipeline

---

*This documentation provides complete technical specifications for the Cherry Fusion Net project, enabling other AI systems to understand the project architecture and usage methods.*
