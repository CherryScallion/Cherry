"""
Standardized EEG-fMRI Slicer for Cherry_Fusion_Net (Reconstructed).

Features:
1. Domain-Standard Preprocessing:
   - EEG: Bandpass Filter (0.5-50Hz) -> Common Average Reference (CAR) -> Robust Scaling.
   - fMRI: Outlier Clipping (1st/99th percentile) -> MinMax Scaling [0,1].
2. Correct HRF Alignment: EEG(t) predicts fMRI(t + delay).
3. Safety: Aggressive NaN/Inf removal before saving.

Usage: python slice.py
"""

import os
import sys
import yaml
import logging
import numpy as np
import mne
import nibabel as nib
from scipy.signal import resample
from typing import Dict, List, Optional, Tuple

# ================= CONFIGURATION =================
# Standard 64 channels (10-20 system)
STANDARD_CHANNELS = [
    'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz',
    'F2', 'F4', 'F6', 'F8', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
    'FC6', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
    'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'P7', 'P5', 'P3',
    'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4',
    'PO8', 'O1', 'Oz', 'O2', 'AF7', 'AF8', 'FT7', 'FT8', 'TP7', 'TP8',
    'P9', 'P10', 'M1', 'M2'
]

# Preprocessing Hyperparams
EEG_LOW_FREQ = 0.5   # Hz, High-pass filter
EEG_HIGH_FREQ = 50.0 # Hz, Low-pass filter
EEG_SFREQ_TARGET = 250 # Hz, Target sampling rate
TARGET_TIME_SAMPLES = 500 # 2 seconds @ 250Hz

# Path Setup
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Use the script directory as project root so paths are consistent regardless of cwd
PROJECT_ROOT = SCRIPT_DIR
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
PROCESSED_EEG_DIR = os.path.join(PROJECT_ROOT, 'data', 'EEG')
PROCESSED_FMRI_DIR = os.path.join(PROJECT_ROOT, 'data', 'fMRI')
CONFIG_PATH = os.path.join(PROJECT_ROOT, 'configs', 'config.yaml')

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

os.makedirs(PROCESSED_EEG_DIR, exist_ok=True)
os.makedirs(PROCESSED_FMRI_DIR, exist_ok=True)

# ================= UTILS =================

def load_config() -> Dict:
    """Load basic config."""
    if not os.path.exists(CONFIG_PATH):
        logger.warning(f"Config not found at {CONFIG_PATH}, using defaults.")
        return {'TR': 2.0, 'alignef_num': 2, 'fmri_dims': [64, 64, 30]}
    
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    
    # Extract flattened config
    model_cfg = cfg.get('model', {})
    return {
        'TR': float(model_cfg.get('TR', 2.0)),
        'alignef_num': int(model_cfg.get('alignef_num', 2)),
        'fmri_dims': tuple(model_cfg.get('fmri_dims', [64, 64, 30])),
        'fmri_channels': int(model_cfg.get('fmri_channels', 30))
    }

def robust_scale_eeg(data: np.ndarray) -> np.ndarray:
    """
    Apply Robust Scaling (Z-score based on IQR) to EEG.
    Ref: MNE-Python standard practices.
    """
    # Calculate Median and IQR (Inter-Quartile Range)
    # axis=-1 (time), keepdims=True to scale per channel independently
    median = np.median(data, axis=-1, keepdims=True)
    q75, q25 = np.percentile(data, [75 ,25], axis=-1, keepdims=True)
    iqr = q75 - q25
    
    # Avoid division by zero
    iqr[iqr == 0] = 1.0
    
    # Scale
    scaled = (data - median) / iqr
    
    # Clip extreme outliers (e.g., > 20 sigma)
    # Deep Learning doesn't like Inf/Large numbers
    scaled = np.clip(scaled, -20.0, 20.0)
    
    return scaled

def process_eeg_slice(raw_mne: mne.io.BaseRaw, start_idx: int, stop_idx: int) -> np.ndarray:
    """
    Extract and process a single EEG slice.
    Steps: Select Channels -> Resample -> Robust Scale.
    Note: Filtering and CAR should ideally be done on the whole raw file first.
    """
    # 1. Get data chunk
    # raw_mne.get_data() returns [n_channels, n_times]
    data = raw_mne.get_data(start=start_idx, stop=stop_idx) # shape: (C_orig, T)
    
    # 2. Standardize Channels (Map to STANDARD_CHANNELS)
    n_target = len(STANDARD_CHANNELS)
    n_time = data.shape[1]
    out_data = np.zeros((n_target, n_time), dtype=np.float32)
    
    # Create channel mapping
    raw_chs = raw_mne.ch_names
    ch_map = {name: i for i, name in enumerate(raw_chs)}
    
    for i, target_ch in enumerate(STANDARD_CHANNELS):
        if target_ch in ch_map:
            out_data[i, :] = data[ch_map[target_ch], :]
        else:
            # Missing channel: leave as 0 (or gaussian noise if preferred)
            pass
            
    # 3. Resample to Target Length (500) if necessary
    if n_time != TARGET_TIME_SAMPLES:
        out_data = resample(out_data, TARGET_TIME_SAMPLES, axis=1)
    
    # 4. Robust Scaling (Per slice is okay, but better if global statistics used)
    # Here we do per-slice for simplicity and memory efficiency
    out_data = robust_scale_eeg(out_data)
    
    return out_data.astype(np.float32)

def normalize_fmri_volume(vol: np.ndarray, target_dims: tuple) -> np.ndarray:
    """
    Resize and Robust Min-Max Normalize fMRI.
    """
    # 1. Resize (Simple interpolation for speed)
    # Expected input: (X, Y, Z)
    # We need to map to target_dims (e.g. 64, 64, 30)
    
    from scipy.ndimage import zoom
    current_dims = vol.shape
    zoom_factors = [t / c for t, c in zip(target_dims, current_dims)]
    
    # Order=1 (Bilinear) is fast and sufficient
    vol_resized = zoom(vol, zoom_factors, order=1)
    
    # 2. Robust Min-Max Normalization
    # Clip bottom 1% and top 1% to remove spike artifacts
    p01, p99 = np.percentile(vol_resized, [1, 99])
    vol_clipped = np.clip(vol_resized, p01, p99)
    
    # Scale to [0, 1]
    if p99 > p01:
        vol_norm = (vol_clipped - p01) / (p99 - p01)
    else:
        vol_norm = np.zeros_like(vol_clipped)
        
    # 3. Reshape to [Channels, H, W] -> [30, 64, 64]
    # Assuming target_dims is (64, 64, 30) -> (H, W, C)
    # We need to transpose to (C, H, W) for PyTorch
    vol_norm = np.transpose(vol_norm, (2, 0, 1))
    
    return vol_norm.astype(np.float32)

# ================= CORE LOGIC =================

def process_subject(subj_id: str, eeg_files: list, fmri_files: list, cfg: dict):
    """Process paired files for one subject."""
    tr = cfg['TR']
    alignef_num = cfg['alignef_num']
    fmri_dims = cfg['fmri_dims']
    
    # We assume 1-to-1 pairing of runs
    n_pairs = min(len(eeg_files), len(fmri_files))
    
    total_saved = 0
    
    for i in range(n_pairs):
        eeg_path = eeg_files[i]
        fmri_path = fmri_files[i]
        
        logger.info(f"Processing {subj_id} Pair {i+1}: EEG={os.path.basename(eeg_path)}, fMRI={os.path.basename(fmri_path)}")
        
        # --- LOAD & PRE-PROCESS EEG (Global) ---
        try:
            # Use MNE to load
            if eeg_path.endswith('.set'):
                raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose=False)
            elif eeg_path.endswith('.vhdr'):
                raw = mne.io.read_raw_brainvision(eeg_path, preload=True, verbose=False)
            else:
                # Fallback
                raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose=False)
            
            # 1. Filter (0.5 - 50 Hz)
            raw.filter(EEG_LOW_FREQ, EEG_HIGH_FREQ, verbose=False)
            
            # 2. Common Average Reference (CAR)
            # Set mapping first to avoid errors with non-EEG channels
            # Assuming all standard channels are 'eeg' type
            raw.set_eeg_reference('average', projection=False, verbose=False)
            
        except Exception as e:
            logger.error(f"Failed to load/preprocess EEG {eeg_path}: {e}")
            continue

        # --- LOAD fMRI ---
        try:
            fmri_img = nib.load(fmri_path)
            fmri_data = fmri_img.get_fdata() # (X, Y, Z, Time)
        except Exception as e:
            logger.error(f"Failed to load fMRI {fmri_path}: {e}")
            continue
            
        # --- ALIGNMENT & SLICING ---
        
        # Calculate number of chunks based on TR
        # EEG time
        eeg_duration = raw.times[-1]
        n_tr_eeg = int(eeg_duration // tr)
        n_tr_fmri = fmri_data.shape[-1]
        
        # Valid paired length
        n_samples = min(n_tr_eeg, n_tr_fmri)
        
        # Arrays to hold slices
        eeg_indices = list(range(n_samples))
        fmri_indices = list(range(n_samples))
        
        # [CRITICAL FIX] HRF Alignment
        # EEG(t) predicts fMRI(t + delay)
        # We drop the LAST 'alignef_num' from EEG
        # We drop the FIRST 'alignef_num' from fMRI
        if alignef_num > 0 and n_samples > alignef_num:
            eeg_indices = eeg_indices[:-alignef_num]
            fmri_indices = fmri_indices[alignef_num:]
            
            logger.info(f"  Applied HRF Alignment: {n_samples} -> {len(eeg_indices)} samples.")
        else:
            logger.warning("  Sequence too short for alignment or alignef_num=0.")
            
        # Loop and Save
        current_saved = 0
        for e_idx, f_idx in zip(eeg_indices, fmri_indices):
            # 1. Extract EEG Slice
            # Time range: e_idx * TR to (e_idx+1) * TR
            start_sample = int(e_idx * tr * raw.info['sfreq'])
            stop_sample = int((e_idx + 1) * tr * raw.info['sfreq'])
            
            eeg_slice = process_eeg_slice(raw, start_sample, stop_sample)
            
            # 2. Extract fMRI Volume
            fmri_vol = fmri_data[..., f_idx]
            fmri_processed = normalize_fmri_volume(fmri_vol, fmri_dims)
            
            # 3. Safety Check (NaN/Inf)
            if not np.isfinite(eeg_slice).all():
                eeg_slice = np.nan_to_num(eeg_slice, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.isfinite(fmri_processed).all():
                fmri_processed = np.nan_to_num(fmri_processed, nan=0.0, posinf=0.0, neginf=0.0)
            
            # 4. Save
            # Naming: [Dataset]_[SubID]_[FileID]_[SliceID].npz
            save_name = f"dataset_{subj_id}_{i}_{current_saved}"
            
            np.savez_compressed(
                os.path.join(PROCESSED_EEG_DIR, f"{save_name}.npz"),
                data=eeg_slice,
                sfreq=EEG_SFREQ_TARGET
            )
            
            np.save(
                os.path.join(PROCESSED_FMRI_DIR, f"{save_name}.npy"),
                fmri_processed
            )
            
            current_saved += 1
            
        total_saved += current_saved
        logger.info(f"  Saved {current_saved} slices.")

def main():
    logger.info("Starting Data Slicing Pipeline (Reconstructed)...")
    
    cfg = load_config()
    logger.info(f"Config: {cfg}")
    
    # Find subjects
    # Prefer folders named with digits only (e.g. '01', '32', '100') to match local workflow
    # and ignore any folders containing 'sub-32' to better interoperate with organize.py.
    subjects = []
    for d in os.listdir(RAW_DATA_DIR):
        p = os.path.join(RAW_DATA_DIR, d)
        if not os.path.isdir(p):
            continue
        # Explicit ignore for legacy folder named 'sub-32' (per request)
        if 'sub-32' in d:
            continue
        if d.isdigit():
            subjects.append(d)

    # Fallback to original behavior if no numeric folders are found
    if not subjects:
        subjects = [d for d in os.listdir(RAW_DATA_DIR) if d.startswith('sub-') and os.path.isdir(os.path.join(RAW_DATA_DIR, d))]

    subjects.sort()

    if not subjects:
        logger.error("No subjects found in data directory!")
        return

    for subj in subjects:
        subj_dir = os.path.join(RAW_DATA_DIR, subj)
        
        # Naive file finding (customize based on your folder structure)
        # Looking for all .set/.vhdr files and .nii/.nii.gz files recursively
        eeg_files = []
        fmri_files = []
        
        for root, _, files in os.walk(subj_dir):
            for f in files:
                if f.endswith('.set') or f.endswith('.vhdr'):
                    eeg_files.append(os.path.join(root, f))
                elif f.endswith('.nii') or f.endswith('.nii.gz'):
                    fmri_files.append(os.path.join(root, f))
                    
        eeg_files.sort()
        fmri_files.sort()
        # Prefer 4D fMRI files (functional sequences) when multiple volumes present
        # Some subjects contain both a 3D structural and a 4D functional file; choose 4D for slicing.
        def _is_4d_nifti(path: str) -> bool:
            try:
                img = nib.load(path)
                shp = getattr(img, 'shape', None)
                if shp is None:
                    return False
                return len(shp) >= 4
            except Exception:
                return False

        try:
            fmri_4d = [p for p in fmri_files if p.endswith('.nii') or p.endswith('.nii.gz') and _is_4d_nifti(p)]
            # If any 4D files exist, prefer them and discard 3D structural files
            if fmri_4d:
                fmri_files = fmri_4d
                logger.info(f"  Selected {len(fmri_files)} 4D fMRI file(s) for subject {subj}")
        except Exception:
            # If inspection fails for any reason, fall back to original list
            logger.warning(f"  fMRI 4D detection failed for subject {subj}; using all discovered files")

        if not eeg_files or not fmri_files:
            logger.warning(f"Skipping {subj}: Missing EEG or fMRI files.")
            continue
            
        process_subject(subj, eeg_files, fmri_files, cfg)
        
    logger.info("Slicing Complete.")

if __name__ == '__main__':
    main()