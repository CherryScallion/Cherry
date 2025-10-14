#!/usr/bin/env python3

import os
import glob
from pathlib import Path


def get_project_root():
    current_file = Path(__file__).resolve()
    for parent in current_file.parents:
        if (parent / "slice.py").exists():
            return parent
    return current_file.parent


def find_slice_files(directory):
    if not directory.exists():
        return []
    npy_files = list(directory.glob("*.npy"))
    npz_files = list(directory.glob("*.npz"))
    return sorted(npy_files + npz_files)


def cleanup_files(files):
    success_count = 0
    error_count = 0
    
    for file_path in files:
        try:
            file_path.unlink()
            success_count += 1
        except OSError:
            error_count += 1
    
    return success_count, error_count


def main():
    project_root = get_project_root()
    fmri_dir = project_root / "data" / "fMRI"
    eeg_dir = project_root / "data" / "EEG"
    
    fmri_files = find_slice_files(fmri_dir)
    eeg_files = find_slice_files(eeg_dir)
    all_files = fmri_files + eeg_files
    
    if not all_files:
        return
    
    success_count, error_count = cleanup_files(all_files)
    
    print(f"Deleted: {success_count} files")
    if error_count > 0:
        print(f"Failed: {error_count} files")


if __name__ == "__main__":
    main()