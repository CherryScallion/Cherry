#!/usr/bin/env python3
"""
Debug script to test data loading issues in train.py
"""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("🔍 Debug: Testing data loading...")
print(f"Current working directory: {os.getcwd()}")
print(f"Script directory: {os.path.dirname(__file__)}")

# Test imports
try:
    from src.utils.data_loader import find_slice_files
    print("✅ Successfully imported find_slice_files")
except Exception as e:
    print(f"❌ Failed to import find_slice_files: {e}")
    sys.exit(1)

# Test data directories
eeg_dir = "data/EEG"
fmri_dir = "data/fMRI"

print(f"\n📁 Testing directories:")
print(f"EEG dir: {eeg_dir}")
print(f"EEG dir exists: {os.path.exists(eeg_dir)}")
print(f"EEG dir absolute: {os.path.abspath(eeg_dir)}")

print(f"fMRI dir: {fmri_dir}")
print(f"fMRI dir exists: {os.path.exists(fmri_dir)}")
print(f"fMRI dir absolute: {os.path.abspath(fmri_dir)}")

# Test find_slice_files
if os.path.exists(eeg_dir):
    print(f"\n🔍 Testing find_slice_files...")
    try:
        eeg_files = find_slice_files(eeg_dir)
        print(f"✅ Found {len(eeg_files)} EEG files")
        if len(eeg_files) > 0:
            print(f"First 3 files:")
            for i, f in enumerate(eeg_files[:3]):
                print(f"  {i+1}. {f}")
    except Exception as e:
        print(f"❌ Error in find_slice_files: {e}")
        import traceback
        traceback.print_exc()

# Test fMRI files
if os.path.exists(fmri_dir):
    print(f"\n🔍 Testing fMRI files...")
    try:
        fmri_files = []
        if os.path.exists(eeg_dir):
            eeg_files = find_slice_files(eeg_dir)
            for eeg_file in eeg_files:
                fmri_file = eeg_file.replace('EEG', 'fMRI').replace('.npz', '.npy')
                if os.path.exists(fmri_file):
                    fmri_files.append(fmri_file)
                else:
                    print(f"⚠️  Missing fMRI file: {fmri_file}")
        
        print(f"✅ Found {len(fmri_files)} fMRI files")
        if len(fmri_files) > 0:
            print(f"First 3 fMRI files:")
            for i, f in enumerate(fmri_files[:3]):
                print(f"  {i+1}. {f}")
    except Exception as e:
        print(f"❌ Error processing fMRI files: {e}")
        import traceback
        traceback.print_exc()

print(f"\n🎯 Summary:")
print(f"EEG files: {len(eeg_files) if 'eeg_files' in locals() else 0}")
print(f"fMRI files: {len(fmri_files) if 'fmri_files' in locals() else 0}")
