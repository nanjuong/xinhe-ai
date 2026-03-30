from src.transformer import LightweightTransformer
from src.optimizations import EfficientTransformer
import torch

# 示例1: 使用基础轻量级Transformer
print("=== Example 1: Basic Lightweight Transformer ===")
src_vocab_size = 500
tgt_vocab_size = 500

# 创建模型
model = LightweightTransformer(
    src_vocab_size=src_vocab_size,
    tgt_vocab_size=tgt_vocab_size,
    d_model=64,      # 较小的模型维度
    num_heads=2,     # 较少的注意力头
    num_layers=2,    # 较少的层
    d_ff=128,        # 较小的前馈网络维度
    dropout=0.1
)

print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

# 生成示例输入
batch_size = 4
seq_length = 8
src = torch.randint(0, src_vocab_size, (batch_size, seq_length))
tgt = torch.randint(0, tgt_vocab_size, (batch_size, seq_length))

# 前向传播
output = model(src, tgt)
print(f"Input shape: {src.shape}")
print(f"Output shape: {output.shape}")

# 示例2: 使用高效Transformer
print("\n=== Example 2: Efficient Transformer ===")
efficient_model = EfficientTransformer(
    src_vocab_size=src_vocab_size,
    tgt_vocab_size=tgt_vocab_size,
    d_model=32,      # 更小的模型维度
    num_heads=1,     # 单个注意力头
    num_layers=1,    # 单层
    d_ff=64,         # 更小的前馈网络维度
    dropout=0.1
)

print(f"Efficient model parameters: {sum(p.numel() for p in efficient_model.parameters())}")

# 前向传播
efficient_output = efficient_model(src, tgt)
print(f"Input shape: {src.shape}")
print(f"Output shape: {efficient_output.shape}")

print("\n=== Usage Tips ===")
print("1. 对于资源受限的环境，使用EfficientTransformer")
print("2. 调整d_model、num_heads、num_layers等参数以平衡性能和资源消耗")
print("3. 对于小型任务，可进一步减小模型尺寸")
print("4. 对于生产环境，考虑使用量化和剪枝等优化技术")