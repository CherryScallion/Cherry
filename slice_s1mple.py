#!/usr/bin/env python3
"""
slice_s1mple.py - 简化版数据切片脚本
自动检测所有文件，使用简单命名：[第n个切片].npy/npz
"""

import os
import sys
import glob
import numpy as np
import nibabel as nib
from pathlib import Path
import logging
import yaml

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 标准64通道排序，与slice.py保持一致
STANDARD_CHANNELS = [
    'Fp1', 'Fpz', 'Fp2', 'AF3', 'AF4', 'F7', 'F5', 'F3', 'F1', 'Fz',
    'F2', 'F4', 'F6', 'F8', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4',
    'FC6', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
    'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'P7', 'P5', 'P3',
    'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4',
    'PO8', 'O1', 'Oz', 'O2', 'AF7', 'AF8', 'FT7', 'FT8', 'TP7', 'TP8',
    'P9', 'P10', 'M1', 'M2'
]

def load_config():
    """从config.yaml加载配置参数"""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, "configs", "config.yaml")
    
    if not os.path.exists(config_path):
        logger.warning(f"Config file not found at {config_path}, using defaults")
        return {
            'TR': 1.2,
            'eeg_channels': 64,
            'target_sfreq': 500,
            'fmri_dims': [64, 64, 32]
        }
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 提取模型配置
        model_config = config.get('model', {})
        
        return {
            'TR': model_config.get('TR', 1.2),
            'eeg_channels': model_config.get('eeg_channels', 64),
            'target_sfreq': model_config.get('target_sfreq', 500),
            'fmri_dims': model_config.get('fmri_dims', [64, 64, 32]),
            'fmri_channels': model_config.get('fmri_channels', 30)
        }
    except Exception as e:
        logger.error(f"Error loading config: {e}, using defaults")
        return {
            'TR': 1.2,
            'eeg_channels': 64,
            'target_sfreq': 500,
            'fmri_dims': [64, 64, 32],
            'fmri_channels': 30
        }

def resample_fmri_volume(volume, target_dims):
    """重采样fMRI体积到目标维度"""
    original_shape = volume.shape
    target_shape = tuple(target_dims)
    
    # 如果已经是目标尺寸，直接返回
    if original_shape == target_shape:
        return volume.astype(np.float32)
    
    # 使用scipy进行重采样
    try:
        from scipy.ndimage import zoom
        zoom_factors = [target_shape[i] / original_shape[i] for i in range(3)]
        resampled = zoom(volume, zoom_factors, order=1, mode='nearest')
        logger.debug(f"Resampled fMRI from {original_shape} to {resampled.shape}")
        return resampled.astype(np.float32)
    except ImportError:
        logger.warning("scipy not available, using simple interpolation")
        return simple_resample_3d(volume, target_shape)

def simple_resample_3d(volume, target_shape):
    """简单的3D重采样（无scipy依赖）"""
    original_shape = volume.shape
    
    # 创建坐标网格
    x_coords = np.linspace(0, original_shape[0] - 1, target_shape[0])
    y_coords = np.linspace(0, original_shape[1] - 1, target_shape[1])
    z_coords = np.linspace(0, original_shape[2] - 1, target_shape[2])
    
    # 创建网格
    X, Y, Z = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
    
    # 使用最近邻插值
    resampled = np.zeros(target_shape, dtype=np.float32)
    
    for i in range(target_shape[0]):
        for j in range(target_shape[1]):
            for k in range(target_shape[2]):
                # 找到最近邻
                x_idx = int(round(X[i, j, k]))
                y_idx = int(round(Y[i, j, k]))
                z_idx = int(round(Z[i, j, k]))
                
                # 限制索引范围
                x_idx = max(0, min(x_idx, original_shape[0] - 1))
                y_idx = max(0, min(y_idx, original_shape[1] - 1))
                z_idx = max(0, min(z_idx, original_shape[2] - 1))
                
                resampled[i, j, k] = volume[x_idx, y_idx, z_idx]
    
    logger.debug(f"Simple resampled fMRI from {original_shape} to {resampled.shape}")
    return resampled

def find_all_data_files(data_dir):
    """查找所有数据文件（NIfTI和EEG）"""
    data_files = []
    
    # 搜索所有.nii.gz文件（fMRI）
    nifti_pattern = os.path.join(data_dir, "**", "*.nii.gz")
    nifti_files = glob.glob(nifti_pattern, recursive=True)
    
    # 搜索所有.set文件（EEG）
    eeg_pattern = os.path.join(data_dir, "**", "*.set")
    eeg_files = glob.glob(eeg_pattern, recursive=True)
    
    # 搜索所有.bdf文件（EEG）
    bdf_pattern = os.path.join(data_dir, "**", "*.bdf")
    bdf_files = glob.glob(bdf_pattern, recursive=True)
    
    # 搜索所有.edf文件（EEG）
    edf_pattern = os.path.join(data_dir, "**", "*.edf")
    edf_files = glob.glob(edf_pattern, recursive=True)
    
    # 搜索所有BrainVision文件（EEG）
    vhdr_pattern = os.path.join(data_dir, "**", "*.vhdr")
    vhdr_files = glob.glob(vhdr_pattern, recursive=True)
    
    all_files = nifti_files + eeg_files + bdf_files + edf_files + vhdr_files
    
    for file_path in all_files:
        if os.path.isfile(file_path):
            data_files.append(file_path)
    
    logger.info(f"Found {len(nifti_files)} NIfTI files")
    logger.info(f"Found {len(eeg_files)} .set files")
    logger.info(f"Found {len(bdf_files)} .bdf files")
    logger.info(f"Found {len(edf_files)} .edf files")
    logger.info(f"Found {len(vhdr_files)} BrainVision (.vhdr) files")
    logger.info(f"Total: {len(data_files)} data files")
    
    return sorted(data_files)

def extract_slices_from_eeg(eeg_path, output_dir, tr, target_sfreq):
    """从EEG文件中提取切片，支持多种格式包括BrainVision"""
    try:
        # 检查文件格式并智能加载
        try:
            import mne
            file_ext = os.path.splitext(eeg_path)[1].lower()
            
            logger.info(f"Processing EEG file: {eeg_path}")
            logger.info(f"Detected format: {file_ext}")
            
            # 根据文件扩展名选择加载方法
            if file_ext == '.vhdr':
                # BrainVision格式 (.vhdr/.dat/.vmark)
                logger.info("Loading BrainVision format (.vhdr)")
                raw = mne.io.read_raw_brainvision(eeg_path, preload=True)
            elif file_ext == '.set':
                # EEGLAB格式
                logger.info("Loading EEGLAB format (.set)")
                raw = mne.io.read_raw_eeglab(eeg_path, preload=True)
            elif file_ext in ['.edf', '.bdf']:
                # EDF/BDF格式
                logger.info(f"Loading EDF/BDF format ({file_ext})")
                raw = mne.io.read_raw_edf(eeg_path, preload=True)
            else:
                logger.warning(f"Unknown format {file_ext}, trying EEGLAB loader")
                raw = mne.io.read_raw_eeglab(eeg_path, preload=True)
            
            data = raw.get_data()  # shape: (n_channels, n_times)
            logger.info(f"EEG data shape: {data.shape}")
            logger.info(f"Channels: {raw.info['nchan']}, Samples: {raw.info['nchan']}")
            
        except ImportError:
            logger.warning("MNE not available, trying alternative method")
            return 0
        except Exception as e:
            logger.error(f"Error loading EEG file with MNE: {e}")
            return 0
        
        # 根据配置参数计算切片参数
        sfreq = raw.info['sfreq']
        samples_per_tr = int(round(tr * sfreq))  # TR对应的样本数
        
        # 如果目标采样频率与原始不同，进行重采样
        if target_sfreq != sfreq:
            logger.info(f"Resampling EEG from {sfreq}Hz to {target_sfreq}Hz")
            raw_resampled = raw.resample(target_sfreq)
            data = raw_resampled.get_data()
            sfreq = target_sfreq
            samples_per_tr = int(round(tr * sfreq))
        
        logger.info(f"Using TR={tr}s, samples_per_tr={samples_per_tr}")
        
        # 通道标准化：将原始通道映射到64个标准通道
        orig_ch_names = raw.ch_names
        logger.info(f"Original channels: {len(orig_ch_names)}")
        
        # 创建标准化的64通道数据
        standardized_data = np.full((len(STANDARD_CHANNELS), data.shape[1]), 0.0, dtype=np.float32)
        
        # 映射现有通道到标准位置
        name_to_idx = {n: i for i, n in enumerate(orig_ch_names)}
        matched_channels = 0
        
        for out_i, ch in enumerate(STANDARD_CHANNELS):
            if ch in name_to_idx:
                in_idx = name_to_idx[ch]
                standardized_data[out_i, :] = data[in_idx, :]
                matched_channels += 1
        
        logger.info(f"Matched {matched_channels}/{len(STANDARD_CHANNELS)} standard channels")
        
        slice_count = 0
        total_samples = standardized_data.shape[1]
        n_slices = total_samples // samples_per_tr
        
        for i in range(n_slices):
            start_idx = i * samples_per_tr
            end_idx = (i + 1) * samples_per_tr
            
            # 提取时间窗口
            slice_data = standardized_data[:, start_idx:end_idx]  # shape: (64, samples_per_tr)
            
            # 简单命名：[第n个切片]
            output_file = os.path.join(output_dir, f"{slice_count}.npz")
            
            # 保存切片，使用与slice.py一致的格式
            np.savez(output_file, 
                    eeg=slice_data.astype(np.float32),  # 使用'eeg'键，与训练器期望一致
                    sfreq=sfreq,
                    ch_names=np.array(STANDARD_CHANNELS, dtype=object))
            
            slice_count += 1
        
        logger.info(f"Saved {slice_count} EEG slices from {os.path.basename(eeg_path)}")
        return slice_count
        
    except Exception as e:
        logger.error(f"Error processing EEG file {eeg_path}: {e}")
        return 0

def extract_slices_from_nifti(nifti_path, output_dir, fmri_dims, fmri_channels):
    """从NIfTI文件中提取切片，生成训练器期望的格式 (fmri_channels, 64, 64)"""
    try:
        # 加载NIfTI文件
        img = nib.load(nifti_path)
        data = img.get_fdata()
        
        logger.info(f"Processing {nifti_path}")
        logger.info(f"Data shape: {data.shape}")
        
        # 确定切片维度
        if len(data.shape) == 4:  # 4D数据 (x, y, z, time)
            # 提取每个时间点的3D体积
            n_volumes = data.shape[3]
            logger.info(f"Extracting {n_volumes} volumes from 4D data")
            
            slice_count = 0
            for t in range(n_volumes):
                volume = data[:, :, :, t]
                
                # 重采样到目标维度
                resampled_vol = resample_fmri_volume(volume, fmri_dims)
                
                # 将3D体积转换为训练器期望的格式 (fmri_channels, height, width)
                # 方法：从Z轴提取fmri_channels个切片，然后调整维度
                target_channels = fmri_channels
                target_height = fmri_dims[1]  # 使用配置中的高度
                target_width = fmri_dims[0]   # 使用配置中的宽度
                
                # 如果Z维度小于fmri_channels，重复切片
                if resampled_vol.shape[2] < target_channels:
                    # 重复切片到fmri_channels个
                    z_slices = []
                    for i in range(target_channels):
                        z_idx = i % resampled_vol.shape[2]
                        z_slices.append(resampled_vol[:, :, z_idx])
                    fmri_data = np.stack(z_slices, axis=0)  # (fmri_channels, height, width)
                else:
                    # 取前fmri_channels个切片
                    fmri_data = resampled_vol[:, :, :target_channels].transpose(2, 0, 1)  # (fmri_channels, height, width)
                
                # 确保维度正确
                if fmri_data.shape != (target_channels, target_height, target_width):
                    # 调整到正确尺寸
                    fmri_data = np.resize(fmri_data, (target_channels, target_height, target_width))
                
                # 简单命名：[第n个切片]
                output_file = os.path.join(output_dir, f"{slice_count}.npy")
                
                # 保存切片
                np.save(output_file, fmri_data.astype(np.float32))
                slice_count += 1
                
        elif len(data.shape) == 3:  # 3D数据 (x, y, z)
            # 重采样到目标维度
            resampled_vol = resample_fmri_volume(data, fmri_dims)
            
            # 将3D体积转换为训练器期望的格式 (fmri_channels, height, width)
            target_channels = fmri_channels
            target_height = fmri_dims[1]  # 使用配置中的高度
            target_width = fmri_dims[0]   # 使用配置中的宽度
            
            # 如果Z维度小于fmri_channels，重复切片
            if resampled_vol.shape[2] < target_channels:
                z_slices = []
                for i in range(target_channels):
                    z_idx = i % resampled_vol.shape[2]
                    z_slices.append(resampled_vol[:, :, z_idx])
                fmri_data = np.stack(z_slices, axis=0)  # (fmri_channels, height, width)
            else:
                fmri_data = resampled_vol[:, :, :target_channels].transpose(2, 0, 1)  # (fmri_channels, height, width)
            
            # 确保维度正确
            if fmri_data.shape != (target_channels, target_height, target_width):
                fmri_data = np.resize(fmri_data, (target_channels, target_height, target_width))
            
            # 简单命名：[第n个切片]
            output_file = os.path.join(output_dir, "0.npy")
            
            # 保存切片
            np.save(output_file, fmri_data.astype(np.float32))
            slice_count = 1
            
        else:
            logger.warning(f"Unsupported data shape: {data.shape}")
            return 0
        
        logger.info(f"Saved {slice_count} slices from {os.path.basename(nifti_path)}")
        return slice_count
        
    except Exception as e:
        logger.error(f"Error processing {nifti_path}: {e}")
        return 0

def process_all_files():
    """处理所有文件"""
    # 加载配置
    config = load_config()
    tr = config['TR']
    target_sfreq = config['target_sfreq']
    fmri_dims = config['fmri_dims']
    fmri_channels = config['fmri_channels']
    
    logger.info("=" * 60)
    logger.info("SLICE S1MPLE - 简化版数据切片")
    logger.info("=" * 60)
    logger.info(f"配置参数:")
    logger.info(f"  TR: {tr}s")
    logger.info(f"  目标采样频率: {target_sfreq}Hz")
    logger.info(f"  fMRI维度: {fmri_dims}")
    logger.info(f"  fMRI通道数: {fmri_channels}")
    
    # 获取脚本目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 设置路径
    data_dir = os.path.join(script_dir, "data")
    eeg_dir = os.path.join(data_dir, "EEG")
    fmri_dir = os.path.join(data_dir, "fMRI")
    
    # 创建输出目录
    os.makedirs(eeg_dir, exist_ok=True)
    os.makedirs(fmri_dir, exist_ok=True)
    
    # 查找所有数据文件
    all_files = find_all_data_files(data_dir)
    
    if not all_files:
        logger.warning("No data files found!")
        return
    
    # 处理所有文件
    total_eeg_slices = 0
    total_fmri_slices = 0
    
    for file_path in all_files:
        logger.info(f"\nProcessing: {file_path}")
        
        # 根据文件扩展名判断类型
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext in ['.set', '.bdf', '.edf', '.vhdr']:
            # EEG文件（包括BrainVision格式）
            slice_count = extract_slices_from_eeg(file_path, eeg_dir, tr, target_sfreq)
            total_eeg_slices += slice_count
        elif file_ext == '.gz' and file_path.endswith('.nii.gz'):
            # fMRI文件
            slice_count = extract_slices_from_nifti(file_path, fmri_dir, fmri_dims, fmri_channels)
            total_fmri_slices += slice_count
        else:
            logger.warning(f"Unsupported file type: {file_path}")
    
    # 输出总结
    logger.info("\n" + "=" * 60)
    logger.info("切片完成总结")
    logger.info("=" * 60)
    logger.info(f"总处理文件数: {len(all_files)}")
    logger.info(f"EEG切片总数: {total_eeg_slices}")
    logger.info(f"fMRI切片总数: {total_fmri_slices}")
    logger.info(f"EEG输出目录: {eeg_dir}")
    logger.info(f"fMRI输出目录: {fmri_dir}")
    
    # 检查输出文件
    eeg_files = glob.glob(os.path.join(eeg_dir, "*.npz"))
    fmri_files = glob.glob(os.path.join(fmri_dir, "*.npy"))
    
    logger.info(f"\n实际生成的文件:")
    logger.info(f"EEG文件: {len(eeg_files)}")
    logger.info(f"fMRI文件: {len(fmri_files)}")
    
    if len(eeg_files) > 0:
        logger.info(f"EEG文件示例: {os.path.basename(eeg_files[0])}")
    if len(fmri_files) > 0:
        logger.info(f"fMRI文件示例: {os.path.basename(fmri_files[0])}")

def main():
    """主函数"""
    try:
        process_all_files()
        logger.info("\n切片处理完成!")
    except Exception as e:
        logger.error(f"切片处理失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
