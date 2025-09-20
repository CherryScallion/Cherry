# ChannelCompressorLite 使用说明

## 概述

`ChannelCompressorLite` 是一个轻量级的通道压缩模块，用于将 EEG 通道嵌入压缩为瓶颈特征图，增强 EEG-fMRI 融合模型的表达能力。

## 核心特性

- **轻量设计**: 使用简单的线性层进行压缩和解码，避免复杂的重建损失
- **OOM 安全**: 内置内存不足时的优雅降级机制
- **灵活配置**: 支持自定义目标形状和潜在维度
- **类型安全**: 支持 float32 和 float16 数据类型

## 接口规范

```python
class ChannelCompressorLite(nn.Module):
    def __init__(self,
                 in_C: int,                    # 输入通道数
                 in_d: int,                    # 输入嵌入维度
                 target_shape: Tuple[int,int,int] = (128, 8, 8),  # 目标形状 (C_u, H, W)
                 latent_dim: int = 256):       # 潜在维度
        super().__init__()
        # ...

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: [B, C, d] - 通道嵌入
        Returns:
            bottleneck_feat: [B, C_u, H, W] - 压缩的瓶颈特征
            aux_loss: None - Lite 模式无重建损失
        """
        # ...
```

## 默认超参数

- `latent_dim = 256`: 潜在空间维度
- `target_shape = (128, 8, 8)`: 目标特征图形状
- `dropout = 0.1`: Dropout 概率
- `activation = ReLU`: 激活函数

## 使用示例

### 基本使用

```python
import torch
from src.models.channel_compressor import ChannelCompressorLite

# 创建压缩器
compressor = ChannelCompressorLite(
    in_C=64,                    # EEG 通道数
    in_d=64,                    # 嵌入维度
    target_shape=(128, 8, 8),   # 目标形状
    latent_dim=256              # 潜在维度
)

# 前向传播
B, C, d = 2, 64, 64
x = torch.randn(B, C, d)        # 通道嵌入
bottleneck_feat, aux_loss = compressor(x)

print(f"输入形状: {x.shape}")           # [2, 64, 64]
print(f"输出形状: {bottleneck_feat.shape}")  # [2, 128, 8, 8]
print(f"辅助损失: {aux_loss}")          # None
```

### 与主模型集成

```python
from src.models import CherryFusionNet

# 创建带通道压缩器的模型
model = CherryFusionNet(
    c_channels=64,
    hidden_dim=64,
    fmri_channels=30,
    use_channel_compressor=True,        # 启用通道压缩器
    compressor_target_shape=(128, 8, 8)  # 压缩器目标形状
)

# 前向传播
time_x = torch.randn(1, 64, 250)
chan_x = torch.randn(1, 64, 500)
freq_x = torch.randn(1, 64, 32, 16)

output = model(time_x, chan_x, freq_x)
print(f"模型输出形状: {output.shape}")  # [1, 30, 64, 64]
```

### 工厂函数

```python
from src.models.channel_compressor import create_channel_compressor

# 使用工厂函数创建
compressor = create_channel_compressor(
    in_C=64,
    in_d=64,
    target_shape=(128, 8, 8),
    latent_dim=256
)
```

## 内存优化

### OOM 处理

当遇到显存不足时，模块会自动切换到轻量级降级模式：

```python
# 自动降级示例
compressor = ChannelCompressorLite(
    in_C=64, 
    in_d=64, 
    target_shape=(256, 16, 16),  # 较大的目标形状
    latent_dim=512               # 较大的潜在维度
)

# 如果 OOM，会自动使用 fallback 模式
bottleneck_feat, aux_loss = compressor(x)
```

### 显存清理

模块在 OOM 时会自动清理 CUDA 缓存：

```python
# 自动调用 torch.cuda.empty_cache() 如果可用
```

## 训练集成

### 在训练循环中使用

```python
# 训练示例
model = CherryFusionNet(use_channel_compressor=True)
optimizer = torch.optim.Adam(model.parameters())

for batch in dataloader:
    time_x, chan_x, freq_x, target = batch
    
    # 前向传播
    output = model(time_x, chan_x, freq_x)
    
    # 计算损失（aux_loss 始终为 None）
    loss = criterion(output, target)
    
    # 反向传播
    loss.backward()
    optimizer.step()
```

## 测试

运行单元测试：

```bash
# 运行所有测试
python -m pytest tests/test_channel_compressor.py -v

# 运行特定测试
python tests/test_channel_compressor.py
```

## 性能考虑

### 显存使用

- **正常模式**: 线性层 + 激活 + Dropout
- **降级模式**: 轻量级线性映射 + 插值

### 计算复杂度

- **压缩**: O(C × d × latent_dim)
- **解码**: O(latent_dim × C_u × H × W)

### 推荐配置

对于 6GB 显存 GPU：

```python
# 保守配置
compressor = ChannelCompressorLite(
    in_C=64,
    in_d=64,
    target_shape=(64, 8, 8),    # 较小的目标形状
    latent_dim=128              # 较小的潜在维度
)

# 激进配置（如果显存充足）
compressor = ChannelCompressorLite(
    in_C=64,
    in_d=64,
    target_shape=(256, 16, 16), # 较大的目标形状
    latent_dim=512              # 较大的潜在维度
)
```

## 故障排除

### 常见问题

1. **OOM 错误**: 减小 `target_shape` 或 `latent_dim`
2. **形状不匹配**: 检查输入张量的通道数和嵌入维度
3. **梯度消失**: 检查学习率和权重初始化

### 调试模式

```python
# 启用详细日志
import logging
logging.basicConfig(level=logging.INFO)

# 运行模型
model = CherryFusionNet(use_channel_compressor=True)
```

## API 参考

### ChannelCompressorLite

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| `in_C` | int | - | 输入通道数 |
| `in_d` | int | - | 输入嵌入维度 |
| `target_shape` | Tuple[int,int,int] | (128, 8, 8) | 目标形状 (C_u, H, W) |
| `latent_dim` | int | 256 | 潜在空间维度 |

### 方法

- `forward(x)`: 前向传播，返回 `(bottleneck_feat, aux_loss)`
- `extra_repr()`: 返回模块的字符串表示

### 工厂函数

- `create_channel_compressor(in_C, in_d, target_shape, latent_dim)`: 创建压缩器实例
