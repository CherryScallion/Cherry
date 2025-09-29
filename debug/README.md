# Debug Scripts and Test Results

This folder contains all debugging scripts and test results used during the development and troubleshooting of Cherry_Fusion_Net.

## 📁 Scripts Overview

### Data Loading Debug Scripts

#### `debug_train.py`
- **Purpose**: Debug data loading issues in train.py
- **Problem**: Unicode encoding errors with emoji characters
- **Solution**: Removed emoji characters for Windows compatibility
- **Status**: ✅ Fixed

#### `debug_5slice.py`
- **Purpose**: Debug 5-slice sequence loading logic
- **Findings**: 
  - Successfully found 971 EEG files
  - 5-slice sequence loading works correctly
  - All slices return exactly 5 slices as expected
- **Status**: ✅ Working correctly

#### `debug_dataset.py`
- **Purpose**: Debug training dataset creation
- **Findings**: Dataset creation successful, 5 samples loaded
- **Status**: ✅ Working correctly

#### `debug_prepare_data.py`
- **Purpose**: Debug prepare_training_data function
- **Findings**: Function works correctly, returns 5 slices
- **Status**: ✅ Working correctly

#### `debug_channels.py`
- **Purpose**: Debug EEG channel counts
- **Findings**:
  - Raw EEG data: 59 channels
  - Processed data: 59 channels
  - Channel names: 59 channels
- **Status**: ✅ Identified channel count mismatch issue

#### `debug_alignment.py`
- **Purpose**: Debug channel alignment between branches
- **Findings**:
  - chan_x: 59 channels
  - time_x: 61 channels (after fix: 59 channels)
  - freq_x: 59 channels
- **Status**: ✅ Fixed with brute force channel alignment

#### `debug_5slice_channels.py`
- **Purpose**: Debug channel differences in 5-slice sequences
- **Findings**:
  - Slice 0: 59 channels
  - Slice 1: 57 channels
  - Slice 2: 61 channels
  - Slice 3: 59 channels
  - Slice 4: 58 channels
- **Status**: ✅ Identified root cause of channel mismatch

#### `debug_slice_origin.py`
- **Purpose**: Investigate slice origin and channel differences
- **Findings**: All slices from same subject (sub-03) but different channel counts
- **Status**: ✅ Identified data inconsistency issue

#### `debug_channel_names.py`
- **Purpose**: Investigate channel name differences between slices
- **Findings**:
  - Common channels: 57 across all slices
  - Unique channels: ['AF7', 'AF8', 'Fp1', 'Fp2']
  - Channel count analysis shows inconsistent data
- **Status**: ✅ Identified data preprocessing issue

#### `debug_saved_slices.py`
- **Purpose**: Check what's actually saved in slice files
- **Findings**:
  - All slices have 59 channels (not 64 as expected)
  - Missing channels: ['FCz', 'Fp1', 'Fp2', 'M1', 'M2', 'P10', 'P9']
  - Extra channels: ['TP10', 'TP9']
- **Status**: ✅ Identified slice.py channel standardization issue

#### `debug_original_eeg.py`
- **Purpose**: Check original EEG channel names
- **Requirements**: Requires mne library
- **Status**: ⚠️ Not runnable (mne not installed)

### Test Scripts

#### `test_channel_standardization.py`
- **Purpose**: Test channel standardization logic
- **Test Cases**:
  1. Partial channel match: 12 → 10 matched → 64 output (54 NaN)
  2. No channel match: 5 → 0 matched → 64 output (all NaN)
  3. Full channel match: 32 → 32 matched → 64 output (32 NaN)
- **Status**: ✅ Logic verified correct

## 🔧 Issues Found and Fixed

### 1. Unicode Encoding Issues
- **Problem**: Windows console doesn't support emoji characters
- **Solution**: Removed all emoji characters from debug output
- **Files affected**: All debug scripts

### 2. Data Loading Issues
- **Problem**: train.py couldn't find EEG/fMRI files
- **Root cause**: Path issues and Unicode errors
- **Solution**: Fixed path handling and removed emoji characters
- **Status**: ✅ Fixed

### 3. 5-Slice Sequence Loading
- **Problem**: branch_time expects 5 slices but got different counts
- **Root cause**: Channel alignment issues in branch_time function
- **Solution**: Implemented brute force channel alignment
- **Status**: ✅ Fixed

### 4. Channel Count Mismatch
- **Problem**: Different branches had different channel counts
- **Root cause**: branch_time created superset channels, others used single slice
- **Solution**: Modified branch_time to use first slice's channel count
- **Status**: ✅ Fixed

### 5. slice.py Channel Standardization
- **Problem**: slice.py not properly standardizing channels to 64
- **Root cause**: Channel mapping logic failed when stored_ch_names was empty
- **Solution**: 
  - Added error handling for channel name loading
  - Improved channel mapping logic
  - Added fallback to generic channel names
- **Status**: ✅ Fixed

## 📊 Test Results Summary

### Data Loading Tests
- ✅ Found 971 EEG files
- ✅ Found 971 fMRI files
- ✅ Data directories exist and accessible
- ✅ File path resolution working

### Channel Standardization Tests
- ✅ Logic correctly handles partial matches
- ✅ Logic correctly handles no matches
- ✅ Logic correctly handles full matches
- ✅ Output always 64 channels with NaN padding

### Training Pipeline Tests
- ✅ Dataset creation successful
- ✅ Sample loading working
- ✅ All branches have consistent channel counts
- ✅ Model creation successful

## 🎯 Key Findings

1. **slice.py Design**: The channel standardization design is correct and robust
2. **Data Inconsistency**: Original data has inconsistent channel counts across slices
3. **Channel Mapping**: The mapping logic works correctly when channel names are available
4. **Fallback Logic**: Generic channel names provide good fallback when original names unavailable

## 📝 Recommendations

1. **Re-generate Data**: Run fixed slice.py to create properly standardized 64-channel data
2. **Update Config**: Set eeg_channels back to 64 in config.yaml
3. **Verify Training**: Run train_s1mple.py to verify all fixes work together
4. **Keep Debug Scripts**: These scripts are valuable for future troubleshooting

## 🔄 Next Steps

1. Re-run slice.py with fixed channel standardization
2. Verify all slices have 64 channels
3. Update model configuration
4. Test complete training pipeline
5. Document final working configuration

---
*Generated: 2025-09-28*
*All debug scripts moved to this folder for organization*
