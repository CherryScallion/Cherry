<img width="272" height="272" alt="pd2_2" src="https://github.com/user-attachments/assets/027e2d76-e16c-4e16-893b-0f546ceeeb77" />

# EEG-fMRI Fusion Model

A deep learning model for multimodal fusion of EEG and fMRI data.

## Project Structure

- `data/`: Raw and processed data
  - `raw/`: Original EEG and fMRI datasets
  - `processed/`: Preprocessed data in HDF5 format

- `src/`: Source code
  - `utils/`: Utility functions
  - `models/`: Model architecture
  - `preprocessor/`: Data preprocessing
  - `training/`: Training scripts

- `configs/`: Configuration files
- `notebooks/`: Jupyter notebooks for experiments

## Setup

1. Install dependencies
2. Configure data paths in `configs/config.yaml`
3. Run preprocessing
4. Start training

## Usage

```bash
# Preprocess data
python src/preprocessor/eeg_preprocessor.py

# Train model
python src/run.py

```
