#!/usr/bin/env python3
"""
Lightweight verification script.

Usage: run from project root (Cherry_Fusion_Net)
  python verify.py --pre_dir pre --batch_size 2 --device cpu

What it does:
  - Finds the newest `.pth` file in `pre/`
  - Builds paired lists from `data/EEG` (*.npz) and `data/fMRI` (*.npy)
  - Loads the model and GPU preprocessor (if CUDA requested)
  - Runs evaluation over the dataset and reports average loss / SSIM / MSE
"""
import os
import sys
import glob
import argparse
import time
from typing import List, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm


def ensure_src_on_path():
    # Ensure `src` is importable when running this script from project root
    root = os.path.dirname(os.path.abspath(__file__))
    # Add project root so `src` is importable as a package (e.g. `src.training.trainer`).
    # Importing trainer as `src.training.trainer` allows its relative imports (e.g. `..utils`) to work.
    project_root = root
    if project_root not in sys.path:
        sys.path.insert(0, project_root)


ensure_src_on_path()

# Import via the `src` package so relative imports inside trainer.py work
from src.training.trainer import load_config, EEGfMRIDataset
from src.training.loss import _ssim_2d, BalancedSSIM_MSELoss
from src.utils.torch_preprocessor import TorchEEGPreprocessor
from src.models.main_model import CherryFusionNet


def find_latest_pth(pre_dir: str) -> str:
    pths = glob.glob(os.path.join(pre_dir, '*.pth'))
    if not pths:
        return ''
    pths = sorted(pths, key=lambda p: os.path.getmtime(p), reverse=True)
    return pths[0]


def build_pairs(eeg_dir: str, fmri_dir: str) -> Tuple[List[str], List[str]]:
    eegs = sorted(glob.glob(os.path.join(eeg_dir, '*.npz')))
    fmrip = sorted(glob.glob(os.path.join(fmri_dir, '*.npy')))

    # Match by basename without extension
    fmri_map = {os.path.splitext(os.path.basename(p))[0]: p for p in fmrip}
    eeg_list = []
    fmri_list = []
    for e in eegs:
        base = os.path.splitext(os.path.basename(e))[0]
        # Some EEG files may be named like noddi_sub-32_slice00000.npz and fmri noddi_sub-32_slice00000.npy
        if base in fmri_map:
            eeg_list.append(e)
            fmri_list.append(fmri_map[base])
    return eeg_list, fmri_list


def evaluate(model, preprocessor, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_ssim = 0.0
    count = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc='Validation'):
            eeg_raw = batch['eeg_raw'].to(device)
            fmri_y = batch['fmri_y'].to(device)
            if fmri_y.ndim == 3:
                fmri_y = fmri_y.unsqueeze(0)

            # Preprocess
            time_x, chan_x, freq_x, freq_map = preprocessor(eeg_raw)

            pred = model(time_x, chan_x, freq_x, freq_map)

            # Ensure shapes
            if pred.shape != fmri_y.shape:
                # Try to broadcast if possible
                try:
                    fmri_y = fmri_y.expand_as(pred)
                except Exception:
                    raise RuntimeError(f"Shape mismatch pred={pred.shape} vs fmri={fmri_y.shape}")

            loss = criterion(pred, fmri_y).item()

            # SSIM expects 4D tensors
            try:
                ssim_val = _ssim_2d(pred, fmri_y, window_size=11, sigma=1.5, data_range=1.0, size_average=True).item()
            except Exception:
                ssim_val = float('nan')

            mse_val = F.mse_loss(pred, fmri_y).item()

            bs = pred.size(0)
            total_loss += loss * bs
            total_ssim += (ssim_val if not torch.isnan(torch.tensor(ssim_val)) else 0.0) * bs
            total_mse += mse_val * bs
            count += bs

    if count == 0:
        return {'loss': float('nan'), 'ssim': float('nan'), 'mse': float('nan')}

    return {'loss': total_loss / count, 'ssim': total_ssim / count, 'mse': total_mse / count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pre_dir', type=str, default='pre', help='Directory containing .pth models')
    parser.add_argument('--model', type=str, default=None, help='Specific model file to use (path or basename). If omitted, you will be prompted to choose')
    parser.add_argument('--eeg_dir', type=str, default=os.path.join('data', 'EEG'), help='EEG per-slice npz dir')
    parser.add_argument('--fmri_dir', type=str, default=os.path.join('data', 'fMRI'), help='fMRI per-slice npy dir')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--max_samples', type=int, default=0, help='If >0, limit verification to the first N paired samples')
    args = parser.parse_args()

    # Resolve relative paths (when user runs the script from a different cwd)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(args.pre_dir):
        args.pre_dir = os.path.abspath(os.path.join(script_dir, args.pre_dir))
    if not os.path.isabs(args.eeg_dir):
        args.eeg_dir = os.path.abspath(os.path.join(script_dir, args.eeg_dir))
    if not os.path.isabs(args.fmri_dir):
        args.fmri_dir = os.path.abspath(os.path.join(script_dir, args.fmri_dir))

    print(f"Resolved paths: pre_dir={args.pre_dir}, eeg_dir={args.eeg_dir}, fmri_dir={args.fmri_dir}")

    # Locate model file(s)
    pths = sorted(glob.glob(os.path.join(args.pre_dir, '*.pth')), key=lambda p: os.path.getmtime(p), reverse=True)
    if not pths:
        print(f"No .pth files found in {args.pre_dir}. Aborting.")
        sys.exit(1)

    # If the user specified a model path or basename, use that (support absolute/path or basename)
    model_path = None
    if args.model:
        # If exact path provided and exists, use it
        if os.path.isabs(args.model) and os.path.exists(args.model):
            model_path = args.model
        else:
            # Try relative to pre_dir
            candidate = os.path.join(args.pre_dir, args.model)
            if os.path.exists(candidate):
                model_path = candidate
            else:
                # Allow basename selection
                matches = [p for p in pths if os.path.basename(p) == args.model or os.path.splitext(os.path.basename(p))[0] == args.model]
                if matches:
                    model_path = matches[0]
                else:
                    print(f"Requested model '{args.model}' not found under {args.pre_dir}. Available models:")
                    for i, p in enumerate(pths):
                        mtime = time.ctime(os.path.getmtime(p))
                        size = os.path.getsize(p)
                        print(f"  [{i}] {os.path.basename(p)}  ({mtime}, {size} bytes)")
                    sys.exit(1)

    # If no explicit model provided, prompt user to choose from pre_dir
    if model_path is None:
        print("Available models in pre directory:")
        for i, p in enumerate(pths):
            mtime = time.ctime(os.path.getmtime(p))
            size = os.path.getsize(p)
            print(f"  [{i}] {os.path.basename(p)}  ({mtime}, {size} bytes)")
        choice = input("Select model index to use (enter for latest, 'q' to quit): ")
        if choice.strip().lower() in ('q', 'quit'):
            print("Aborted by user.")
            sys.exit(0)
        if choice.strip() == '':
            model_path = pths[0]
        else:
            try:
                idx = int(choice.strip())
                if 0 <= idx < len(pths):
                    model_path = pths[idx]
                else:
                    print("Index out of range, defaulting to latest.")
                    model_path = pths[0]
            except Exception:
                # Fallback: try to match by name
                matches = [p for p in pths if os.path.basename(p) == choice.strip()]
                if matches:
                    model_path = matches[0]
                else:
                    print("Unrecognized choice, defaulting to latest.")
                    model_path = pths[0]

    print(f"Using model: {model_path}")

    # Load config for model construction
    config = load_config()

    device = torch.device('cuda' if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    print(f"Using device: {device}")

    # Build file pairs
    eeg_list, fmri_list = build_pairs(args.eeg_dir, args.fmri_dir)
    if not eeg_list:
        print(f"No paired EEG/fMRI files found under {args.eeg_dir} and {args.fmri_dir}. Aborting.")
        sys.exit(1)

    # Optionally limit samples for quick verification runs
    if args.max_samples and args.max_samples > 0:
        n = min(args.max_samples, len(eeg_list))
        eeg_list = eeg_list[:n]
        fmri_list = fmri_list[:n]

    print(f"Found {len(eeg_list)} paired samples for verification")

    ds = EEGfMRIDataset(eeg_list, fmri_list)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    # Instantiate model
    model = CherryFusionNet(c_channels=64, hidden_dim=64, fmri_channels=30, config=config)

    # Load checkpoint and try to extract state_dict and training metrics if present
    ckpt = torch.load(model_path, map_location='cpu')
    printed_metrics = False
    if isinstance(ckpt, dict):
        # Print known metric keys if present
        metric_keys = ['train_losses', 'val_losses', 'final_validation_loss', 'final_val_loss', 'metrics', 'history']
        found = {k: ckpt[k] for k in metric_keys if k in ckpt}
        if found:
            print("Found training metadata inside checkpoint:")
            for k, v in found.items():
                print(f"  - {k}: {type(v).__name__}")
                # Print short summary for lists / numbers
                try:
                    if isinstance(v, (list, tuple)) and len(v) > 0:
                        print(f"      sample[0..3]: {v[:4]}")
                    else:
                        print(f"      value: {v}")
                except Exception:
                    pass
            printed_metrics = True

    # Load state dict into model (support multiple checkpoint formats)
    try:
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state = ckpt['state_dict']
        elif isinstance(ckpt, dict) and any(isinstance(v, dict) for v in ckpt.values()) and 'model' in ckpt:
            # sometimes saved as {'model': state_dict, ...}
            state = ckpt.get('model') or ckpt.get('state_dict')
        elif isinstance(ckpt, dict) and all(not isinstance(v, dict) for v in ckpt.values()) and any(k.endswith('weight') for k in ckpt.keys()):
            # This looks like a direct state_dict
            state = ckpt
        else:
            state = ckpt

        model.load_state_dict(state)
    except Exception as e:
        # If loading to device fails, try mapping to target device
        try:
            state = ckpt.get('state_dict') if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
            model.load_state_dict(state)
        except Exception as e2:
            print(f"Failed to load model weights: {e2}")
            raise

    model.to(device)

    # Preprocessor
    preprocessor = TorchEEGPreprocessor(config).to(device)
    preprocessor.eval()

    # Loss
    criterion = BalancedSSIM_MSELoss(lambda1=0.5, lambda2=0.5, data_range=1.0)

    print("Starting evaluation...")
    t0 = time.time()
    results = evaluate(model, preprocessor, loader, device, criterion)
    t1 = time.time()

    print("\nVerification results:")
    print(f"  - Samples evaluated: {len(ds)}")
    print(f"  - Avg Loss: {results['loss']:.6f}")
    print(f"  - Avg SSIM: {results['ssim']:.6f}")
    print(f"  - Avg MSE: {results['mse']:.6f}")
    print(f"  - Time elapsed: {t1 - t0:.2f}s")


if __name__ == '__main__':
    main()
