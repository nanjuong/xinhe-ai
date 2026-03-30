import torch
from src.transformer import LightweightTransformer

print("Testing basic functionality...")

# 测试基础Transformer
src_vocab_size = 100
tgt_vocab_size = 100
batch_size = 2
max_seq_length = 5

# 创建模型
model = LightweightTransformer(src_vocab_size, tgt_vocab_size, d_model=32, num_heads=1, num_layers=1, d_ff=64)
print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

# 创建测试数据
src = torch.randint(0, src_vocab_size, (batch_size, max_seq_length))
tgt = torch.randint(0, tgt_vocab_size, (batch_size, max_seq_length))

# 测试前向传播
try:
    output = model(src, tgt)
    print(f"Forward pass successful! Output shape: {output.shape}")
    print("Basic functionality test passed!")
except Exception as e:
    print(f"Error: {e}")
    print("Basic functionality test failed!")