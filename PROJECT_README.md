# Cherry Fusion Net - EEG-fMRI 融合网络项目说明书

## 项目概述

Cherry Fusion Net 是一个深度学习项目，用于将脑电图（EEG）数据融合到功能磁共振成像（fMRI）数据中。该项目实现了一个多分支神经网络架构，能够从EEG信号中提取时域、频域和通道域特征，并通过交叉注意力机制和UNet解码器生成fMRI图像。

## 项目架构

### 核心组件

```
Cherry_Fusion_Net/
├── src/
│   ├── models/                 # 模型定义
│   │   ├── main_model.py      # 主模型架构
│   │   ├── channel_compressor.py # 通道压缩器
│   │   ├── components/        # 模型组件
│   │   │   ├── branches.py   # 三个分支网络
│   │   │   ├── cross_attention.py # 交叉注意力
│   │   │   └── unet.py        # UNet解码器
│   │   └── eeg_preprocessor.py # EEG预处理
│   ├── training/              # 训练相关
│   │   ├── trainer.py        # 训练器
│   │   └── loss.py           # 损失函数
│   ├── utils/                 # 工具函数
│   │   ├── data_loader.py     # 数据加载器
│   │   └── __init__.py        # 模块导出
│   └── run.py                # 主运行脚本
├── data/                      # 数据目录
│   ├── EEG/                  # EEG切片数据
│   └── fMRI/                 # fMRI目标数据
├── configs/                   # 配置文件
│   └── config.yaml           # 主配置
├── slice.py                   # 数据切片工具
└── PROJECT_README.md          # 本说明书
```

## 数据流程

### 1. 数据预处理流程

**输入数据格式：**
- EEG数据：`.npz` 文件，包含 `eeg` (channels, time), `sfreq`, `ch_names`
- fMRI数据：`.npy` 或 `.npz` 文件，形状为 (channels, height, width)

**预处理步骤：**
1. **单切片加载**：用于通道分支和频域分支
2. **5切片序列加载**：用于时域分支（当前切片±2）
3. **特征提取**：
   - 通道特征：`[C, 500]` - 通道域特征
   - 时域特征：`[C, 250]` - 时域特征（来自5切片序列）
   - 频域特征：`[C, F, T]` - 频域特征图

### 2. 模型架构

**CherryFusionNet 主模型：**

```python
class CherryFusionNet(nn.Module):
    def __init__(self, c_channels=64, hidden_dim=64, fmri_channels=30):
        # 三个分支提取器
        self.extractor = MultiBranchExtractor(c_chan=c_channels, hidden_dim=hidden_dim)
        
        # 交叉注意力融合
        self.fusion = cross_attention.ConvFusion(out_hw=64, mid_dim=hidden_dim*2, out_dim=hidden_dim)
        
        # 通道注意力
        self.channel_attention = cross_attention.ChannelAttention(...)
        
        # 通道压缩器（可选）
        self.channel_compressor = ChannelCompressorLite(...)
        
        # UNet解码器
        self.decoder = unet.CompatibleUNetPipeline(...)
```

**三个分支网络：**
- **TimeBranch**：处理时域特征 `[B, C, T] → [B, hidden, T]`
- **ChannelBranch**：处理通道特征 `[B, C, T] → [B, hidden, T]`
- **FrequencyBranch**：处理频域特征 `[B, C, F, T] → [B, hidden, F, T]`

### 3. 数据加载器设计

**核心函数：**
- `load_single_slice(slice_path)`：加载单个切片
- `load_5slice_sequence(current_slice_path, data_dir)`：加载5切片序列
- `preprocess_slice(slice_data)`：预处理单个切片
- `load_training_batch(slice_paths, data_dir)`：训练批处理
- `load_for_inference(slice_path, data_dir)`：推理加载

**5切片逻辑：**
- 当前切片索引 < 2：使用前5个切片 [0,1,2,3,4]
- 当前切片索引 >= 总数-2：使用后5个切片 [n-5,n-4,n-3,n-2,n-1]
- 其他情况：使用当前±2 [idx-2,idx-1,idx,idx+1,idx+2]

## 关键特性

### 1. 多分支特征提取
- **时域分支**：使用5切片序列捕获时间动态
- **通道分支**：提取通道间关系
- **频域分支**：分析频谱特征

### 2. 交叉注意力融合
- 使用ConvFusion模块融合三个分支的特征
- 输出2D特征图用于UNet解码

### 3. 通道压缩器（可选）
- ChannelCompressorLite：将通道嵌入压缩为瓶颈特征
- 支持OOM回退机制
- 与UNet瓶颈特征拼接

### 4. UNet解码器
- CompatibleUNetPipeline：兼容的UNet实现
- 将融合特征解码为fMRI图像

## 使用方法

### 训练

```python
# 使用trainer.py
python src/training/trainer.py \
    --eeg_list data/EEG/file_list.txt \
    --fmri_list data/fMRI/file_list.txt \
    --epochs 100 \
    --batch_size 4 \
    --lr 1e-4
```

### 推理

```python
from src.models.main_model import CherryFusionNet
from src.utils.data_loader import load_for_inference

# 加载模型
model = CherryFusionNet(c_channels=64, hidden_dim=64, fmri_channels=30)
model.load_state_dict(torch.load('checkpoints/best.pth'))

# 加载数据
features = load_for_inference('data/EEG/slice_001.npz', 'data/EEG/')

# 推理
with torch.no_grad():
    output = model(
        features['time_features'].unsqueeze(0),
        features['channel_features'].unsqueeze(0),
        features['frequency_map_features'].unsqueeze(0)
    )
```

### 数据切片

```python
# 使用slice.py进行数据切片
python slice.py --input_dir raw_data/ --output_dir data/ --slice_size 500
```

## 配置参数

### 模型参数
- `c_channels`：EEG通道数（默认64）
- `hidden_dim`：隐藏层维度（默认64）
- `fmri_channels`：fMRI输出通道数（默认30）
- `use_channel_compressor`：是否使用通道压缩器（默认True）

### 训练参数
- `epochs`：训练轮数
- `batch_size`：批次大小
- `lr`：学习率
- `lambda1`, `lambda2`：损失函数权重

### 数据参数
- `slice_size`：切片大小（默认500）
- `sfreq`：采样频率（默认250Hz）

## 损失函数

使用 `BalancedSSIM_MSELoss`：
- SSIM损失：保持结构相似性
- MSE损失：像素级重建
- 平衡权重：λ1 * SSIM + λ2 * MSE

## 文件命名约定

### EEG切片文件
- 新格式：`[dataset_name]_sub-[subject_id]_[file_idx]_[slice_idx].npz`
- 旧格式：`sub-[subject_id]_slice-[file_idx]-[slice_idx].npz`

### fMRI目标文件
- `.npy` 或 `.npz` 格式
- 形状：`(channels, height, width)`
- 值范围：归一化到 [0,1]

## 依赖环境

```python
torch >= 1.9.0
numpy >= 1.21.0
scipy >= 1.7.0
scikit-learn >= 1.0.0
matplotlib >= 3.4.0
pyyaml >= 5.4.0
```

## 项目状态

- ✅ 数据加载器：完成重构，支持单切片和5切片序列
- ✅ 模型架构：多分支网络 + 交叉注意力 + UNet
- ✅ 训练器：支持批处理和验证
- ✅ 通道压缩器：可选增强模块
- ✅ 数据预处理：EEG特征提取
- 🔄 持续优化：性能调优和错误修复

## 注意事项

1. **内存管理**：5切片序列会增加内存使用，建议适当调整batch_size
2. **数据对齐**：确保EEG和fMRI数据在时间上对齐
3. **文件路径**：使用绝对路径或确保相对路径正确
4. **GPU内存**：通道压缩器可能消耗较多GPU内存，支持OOM回退

## 扩展性

项目设计具有良好的扩展性：
- 可以轻松添加新的分支网络
- 支持不同的融合策略
- 可以替换UNet解码器
- 支持多种损失函数组合

---

*本说明书为Cherry Fusion Net项目的完整技术文档，供其他AI系统理解项目架构和使用方法。*
