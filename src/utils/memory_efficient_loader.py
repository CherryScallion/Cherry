"""
内存高效的数据加载器 - 解决 24GB RAM 不足问题

使用内存映射（mmap）和按需加载策略，大幅减少内存占用。
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Optional, Dict
import gc


class MemoryEfficientEEGfMRIDataset(Dataset):
    """
    内存高效的 Dataset，只存储文件路径，按需加载数据。
    
    关键优化:
    1. 使用 mmap_mode='r' 避免全量加载到内存
    2. 每个样本独立加载，不缓存
    3. 支持自动清理文件句柄
    """
    
    def __init__(
        self, 
        eeg_list: List[str], 
        fmri_list: Optional[List[str]] = None,
        data_dir: Optional[str] = None,
        use_cache: bool = False,  # 默认关闭缓存
        cache_size: int = 100  # 如果启用，最多缓存 N 个样本
    ):
        super().__init__()
        self.eeg_list = list(eeg_list)
        self.fmri_list = list(fmri_list) if fmri_list else []
        self.data_dir = data_dir or ""
        self.use_cache = use_cache
        self.cache_size = cache_size
        
        # LRU 缓存（如果启用）
        self._cache = {}
        self._cache_access_order = []
    
    def __len__(self) -> int:
        return len(self.eeg_list)
    
    def clear_cache(self):
        """清理缓存"""
        self._cache.clear()
        self._cache_access_order.clear()
        gc.collect()
    
    def _load_with_mmap(self, path: str, key: Optional[str] = None) -> np.ndarray:
        """
        使用内存映射加载数据，避免全量读入内存。
        
        Args:
            path: 文件路径
            key: 如果是 npz，指定要加载的 key
        
        Returns:
            数据数组（可能是 mmap 对象）
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        
        if path.endswith('.npz'):
            # npz 文件需要特殊处理
            npz_file = np.load(path, mmap_mode='r')
            if key:
                data = npz_file[key]
            else:
                # 取第一个数组
                first_key = list(npz_file.keys())[0]
                data = npz_file[first_key]
            # 注意: mmap 的 npz 需要保持文件对象打开
            # 但这里我们复制数据以避免文件句柄问题
            return np.array(data, copy=True)
        elif path.endswith('.npy'):
            # npy 文件可以直接 mmap
            return np.load(path, mmap_mode='r')
        else:
            # 其他格式，正常加载
            return np.load(path, allow_pickle=True)
    
    def _get_cached_or_load(self, idx: int, loader_func):
        """LRU 缓存辅助函数"""
        if not self.use_cache:
            return loader_func()
        
        if idx in self._cache:
            # 更新访问顺序
            if idx in self._cache_access_order:
                self._cache_access_order.remove(idx)
            self._cache_access_order.append(idx)
            return self._cache[idx]
        
        # 加载新数据
        data = loader_func()
        
        # 如果缓存已满，删除最旧的
        if len(self._cache) >= self.cache_size:
            oldest_idx = self._cache_access_order.pop(0)
            del self._cache[oldest_idx]
        
        # 添加到缓存
        self._cache[idx] = data
        self._cache_access_order.append(idx)
        
        return data
    
    def _load_eeg(self, idx: int) -> tuple:
        """加载 EEG 数据"""
        def loader():
            path = self.eeg_list[idx]
            if path.startswith('dummy_eeg_'):
                # 测试数据
                return np.random.randn(64, 1000).astype(np.float32), 250, [f"CH{i}" for i in range(64)]
            
            data = self._load_with_mmap(path, key='eeg')
            # 尝试获取元数据
            try:
                full_data = np.load(path, allow_pickle=True)
                sfreq = int(full_data.get('sfreq', 250)) if hasattr(full_data, 'get') else 250
                ch_names = full_data.get('ch_names', [f"CH{i}" for i in range(data.shape[0])]).tolist() if hasattr(full_data, 'get') else [f"CH{i}" for i in range(data.shape[0])]
            except:
                sfreq = 250
                ch_names = [f"CH{i}" for i in range(data.shape[0])]
            
            return data, sfreq, ch_names
        
        return self._get_cached_or_load(idx, loader)
    
    def _load_fmri(self, idx: int) -> np.ndarray:
        """加载 fMRI 数据"""
        def loader():
            if idx < len(self.fmri_list):
                path = self.fmri_list[idx]
                if path.endswith('.npy'):
                    arr = self._load_with_mmap(path)
                elif path.endswith('.npz'):
                    arr = self._load_with_mmap(path, key='fmri')
                else:
                    arr = np.random.rand(30, 64, 64).astype('float32')
            else:
                arr = np.random.rand(30, 64, 64).astype('float32')
            
            return arr.astype(np.float32)
        
        return self._get_cached_or_load(idx, loader)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        按需加载单个样本，不缓存预处理结果（除非明确启用）。
        """
        # 导入预处理函数（延迟导入避免循环依赖）
        from ..utils.eeg_preprocessor import branch_chan, branch_time, branch_freq, frequency_map
        from ..utils.data_loader import prepare_training_data
        
        # 加载原始数据
        eeg_data, sfreq, ch_names = self._load_eeg(idx)
        fmri_raw = self._load_fmri(idx)
        
        # 处理 dummy 数据
        if self.eeg_list[idx].startswith('dummy_eeg_'):
            chan = branch_chan(eeg_data, sfreq)
            slices = [(eeg_data[:, i*200:(i+1)*200], sfreq, ch_names) for i in range(5)]
            time_ = branch_time(slices)
            freq = branch_freq(eeg_data, sfreq)
            freq_map = frequency_map(eeg_data, sfreq)
        else:
            # 使用标准预处理流程
            current_slice_path = self.eeg_list[idx]
            data = prepare_training_data([current_slice_path], self.data_dir)
            
            current_slice = data['current_slices'][0]
            sequence_slices = data['sequence_slices'][0]
            
            chan = branch_chan(current_slice.data, current_slice.sfreq)
            time_ = branch_time([s.to_tuple() for s in sequence_slices])
            freq = branch_freq(current_slice.data, current_slice.sfreq)
            freq_map = frequency_map(current_slice.data, current_slice.sfreq)
        
        # 归一化 fMRI
        fmri_tensor = torch.as_tensor(fmri_raw, dtype=torch.float32)
        min_v = fmri_tensor.amin(dim=(-2, -1), keepdim=True)
        max_v = fmri_tensor.amax(dim=(-2, -1), keepdim=True)
        fmri_norm = (fmri_tensor - min_v) / (max_v - min_v + 1e-6)
        
        return {
            'chan_x': torch.as_tensor(chan, dtype=torch.float32),
            'time_x': torch.as_tensor(time_, dtype=torch.float32),
            'freq_x': torch.as_tensor(freq, dtype=torch.float32),
            'freq_map': torch.as_tensor(freq_map, dtype=torch.float32),
            'fmri_y': fmri_norm,
        }
    
    def __del__(self):
        """清理资源"""
        self.clear_cache()


def create_memory_efficient_loader(
    eeg_list: List[str],
    fmri_list: Optional[List[str]] = None,
    batch_size: int = 1,
    num_workers: int = 0,  # Windows 上建议用 0
    shuffle: bool = False,
    **kwargs
):
    """
    创建内存高效的数据加载器。
    
    关键参数:
    - num_workers: Windows 上建议用 0，Linux 可以用 2-4
    - pin_memory: 内存紧张时设为 False
    - persistent_workers: 设为 False 减少内存
    """
    dataset = MemoryEfficientEEGfMRIDataset(eeg_list, fmri_list, **kwargs)
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,  # 内存优化
        persistent_workers=False,  # 内存优化
        prefetch_factor=1 if num_workers > 0 else None,  # 减少预取
    )
    
    return loader, dataset

