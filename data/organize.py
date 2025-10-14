#!/usr/bin/env python3

import os
import shutil
from pathlib import Path
import mne
import re


def get_project_root():
    current_file = Path(__file__).resolve()
    for parent in current_file.parents:
        if (parent / "slice.py").exists():
            return parent
    # If slice.py not found, assume we're in the Cherry_Fusion_Net directory
    return current_file.parent.parent


def find_files(data_dir: Path):
    """Find all EEG and fMRI files"""
    eeg_files = []
    fmri_files = []
    
    print(f"Scanning directory: {data_dir}")
    
    for file_path in data_dir.rglob('*'):
        if not file_path.is_file():
            continue
            
        ext = file_path.suffix.lower()
        
        # EEG files
        if ext in ['.set', '.edf', '.bdf', '.vhdr', '.fif']:
            # Skip .dat/.vmrk if .vhdr exists
            if ext in ['.dat', '.vmrk']:
                vhdr_file = file_path.with_suffix('.vhdr')
                if vhdr_file.exists():
                    print(f"Skipping {file_path.name} (vhdr exists)")
                    continue
            print(f"Found EEG file: {file_path}")
            eeg_files.append(file_path)
        
        # fMRI files
        elif ext in ['.nii', '.nii.gz'] or file_path.name.endswith('.nii.gz'):
            print(f"Found fMRI file: {file_path}")
            fmri_files.append(file_path)
    
    print(f"Total EEG files found: {len(eeg_files)}")
    print(f"Total fMRI files found: {len(fmri_files)}")
    return sorted(eeg_files), sorted(fmri_files)


def convert_eeg(eeg_file: Path, output_path: Path):
    """Convert EEG to .set format only"""
    try:
        # Load based on format
        if eeg_file.suffix.lower() == '.vhdr':
            # Fix BrainVision file references before loading
            fix_brainvision_references(eeg_file)
            raw = mne.io.read_raw_brainvision(eeg_file, preload=True, verbose='ERROR')
        elif eeg_file.suffix.lower() == '.set':
            shutil.copy2(eeg_file, output_path)
            return True
        elif eeg_file.suffix.lower() in ['.edf', '.bdf']:
            raw = mne.io.read_raw_edf(eeg_file, preload=True, verbose='ERROR')
        elif eeg_file.suffix.lower() == '.fif':
            raw = mne.io.read_raw_fif(eeg_file, preload=True, verbose='ERROR')
        else:
            return False
        
        # Convert to .set format only
        mne.export.export_raw(str(output_path), raw, fmt='eeglab', overwrite=True, verbose='ERROR')
        return True
            
    except Exception as e:
        print(f"Error converting {eeg_file.name}: {e}")
        return False


def fix_brainvision_references(vhdr_path: Path):
    """Fix BrainVision file references to match actual filenames"""
    try:
        # Read the .vhdr file
        with open(vhdr_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Get the base name without extension
        base_name = vhdr_path.stem
        
        # Find the directory containing the .vhdr file
        vhdr_dir = vhdr_path.parent
        
        # Look for .dat and .vmrk files with the same base name
        dat_file = vhdr_dir / f"{base_name}.dat"
        vmrk_file = vhdr_dir / f"{base_name}.vmrk"
        
        if dat_file.exists() and vmrk_file.exists():
            # Update the content to reference the correct files
            lines = content.split('\n')
            updated_lines = []
            
            for line in lines:
                if line.startswith('DataFile='):
                    updated_lines.append(f'DataFile={dat_file.name}')
                elif line.startswith('MarkerFile='):
                    updated_lines.append(f'MarkerFile={vmrk_file.name}')
                else:
                    updated_lines.append(line)
            
            # Write the updated content back
            with open(vhdr_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(updated_lines))
            
            print(f"Fixed BrainVision references in {vhdr_path.name}")
            return True
        else:
            print(f"Warning: Could not find matching .dat/.vmrk files for {vhdr_path.name}")
            return False
            
    except Exception as e:
        print(f"Error fixing BrainVision references: {e}")
        return False


def extract_subject_id(file_path: Path):
    """Extract subject ID from path or filename.
    Priority:
    1) Match 'sub-<digits>' anywhere in the full path
    2) Use nearest numeric parent directory (e.g., '.../35/export' -> 'sub-35')
    3) Use first numeric token in filename
    4) Fallback to 'sub-01'
    """
    path_str = str(file_path).lower()
    match = re.search(r"sub-(\d+)", path_str)
    if match:
        return f"sub-{match.group(1).zfill(2)}"

    for part in reversed(file_path.parts):
        if part.isdigit():
            return f"sub-{int(part):02d}"

    filename = file_path.stem.lower()
    match_name = re.search(r"(\d+)", filename)
    if match_name:
        return f"sub-{int(match_name.group(1)):02d}"

    return "sub-01"


def organize_files(data_dir: Path):
    """Main organization function"""
    eeg_files, fmri_files = find_files(data_dir)
    
    if not eeg_files and not fmri_files:
        print("No data files found")
        return
    
    print(f"Found {len(eeg_files)} EEG files, {len(fmri_files)} fMRI files")
    
    # Group by subject
    subjects = set()
    for file_path in eeg_files + fmri_files:
        subjects.add(extract_subject_id(file_path))
    
    # Organize each subject
    for subj_id in sorted(subjects):
        subj_dir = data_dir / subj_id
        subj_dir.mkdir(exist_ok=True)
        
        eeg_dir = subj_dir / "eeg"
        func_dir = subj_dir / "func"
        eeg_dir.mkdir(exist_ok=True)
        func_dir.mkdir(exist_ok=True)
        
        # Process EEG files
        subj_eeg = [f for f in eeg_files if extract_subject_id(f) == subj_id]
        for i, eeg_file in enumerate(subj_eeg):
            output_name = f"{subj_id}_task-rest_run-{i+1:02d}_eeg.set"
            output_path = eeg_dir / output_name
            
            if not output_path.exists():
                success = convert_eeg(eeg_file, output_path)
                if success:
                    print(f"Converted: {eeg_file.name} -> {output_name}")
                else:
                    print(f"Failed to convert: {eeg_file.name}")
        
        # Process fMRI files - prioritize 4D functional images over 3D anatomical
        subj_fmri = [f for f in fmri_files if extract_subject_id(f) == subj_id]
        
        # Separate 4D and 3D fMRI files
        fmri_4d = []
        fmri_3d = []
        
        for fmri_file in subj_fmri:
            try:
                import nibabel as nib
                img = nib.load(fmri_file)
                if len(img.shape) == 4:
                    fmri_4d.append(fmri_file)
                elif len(img.shape) == 3:
                    fmri_3d.append(fmri_file)
            except:
                # If we can't read the file, treat as 3D
                fmri_3d.append(fmri_file)
        
        # Process 4D files first (functional images)
        for i, fmri_file in enumerate(fmri_4d):
            # Ensure proper .nii.gz extension
            if fmri_file.suffix == '.gz' and fmri_file.name.endswith('.nii.gz'):
                output_name = f"{subj_id}_task-rest_run-{i+1:02d}_bold.nii.gz"
            else:
                output_name = f"{subj_id}_task-rest_run-{i+1:02d}_bold{fmri_file.suffix}"
            output_path = func_dir / output_name
            
            if not output_path.exists():
                shutil.copy2(fmri_file, output_path)
                print(f"Copied 4D fMRI: {fmri_file.name} -> {output_name}")
        
        # Process 3D files (anatomical images) if no 4D files found
        if not fmri_4d:
            for i, fmri_file in enumerate(fmri_3d):
                output_name = f"{subj_id}_task-rest_run-{i+1:02d}_bold{fmri_file.suffix}"
                output_path = func_dir / output_name
                
                if not output_path.exists():
                    shutil.copy2(fmri_file, output_path)
                    print(f"Copied 3D fMRI: {fmri_file.name} -> {output_name}")
    
    # Create dataset description
    desc_file = data_dir / "dataset_description.json"
    if not desc_file.exists():
        content = '''{
    "Name": "Cherry_Fusion_Net Dataset",
    "BIDSVersion": "1.6.0",
    "Description": "EEG-fMRI dataset for Cherry_Fusion_Net",
    "Authors": ["Cherry_Fusion_Net"],
    "License": "CC0"
}'''
        with open(desc_file, 'w') as f:
            f.write(content)
    
    print("Organization complete!")


def main():
    project_root = get_project_root()
    data_dir = project_root / "data"
    
    print(f"Project root: {project_root}")
    print(f"Data directory: {data_dir}")
    print(f"Data directory exists: {data_dir.exists()}")
    
    if not data_dir.exists():
        print(f"Data directory not found: {data_dir}")
        return
    
    organize_files(data_dir)


if __name__ == "__main__":
    main()