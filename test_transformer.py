import torch
import time
from src.transformer import LightweightTransformer
from src.optimizations import EfficientTransformer

print("Testing Lightweight Transformer...")

# 测试基础Transformer
src_vocab_size = 1000
tgt_vocab_size = 1000
batch_size = 8
max_seq_length = 10

# 创建模型
model = LightweightTransformer(src_vocab_size, tgt_vocab_size)
print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

# 创建测试数据
src = torch.randint(0, src_vocab_size, (batch_size, max_seq_length))
tgt = torch.randint(0, tgt_vocab_size, (batch_size, max_seq_length))

# 测试前向传播
start_time = time.time()
output = model(src, tgt)
end_time = time.time()
print(f"Lightweight Transformer forward pass time: {end_time - start_time:.4f} seconds")
print(f"Output shape: {output.shape}")

print("\nTesting Efficient Transformer...")

# 测试高效Transformer
efficient_model = EfficientTransformer(src_vocab_size, tgt_vocab_size)
print(f"Efficient model parameters: {sum(p.numel() for p in efficient_model.parameters())}")

# 测试前向传播
start_time = time.time()
efficient_output = efficient_model(src, tgt)
end_time = time.time()
print(f"Efficient Transformer forward pass time: {end_time - start_time:.4f} seconds")
print(f"Output shape: {efficient_output.shape}")

print("\nTesting model size comparison...")

# 计算模型大小
import os
import tempfile

# 保存模型
with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
    torch.save(model.state_dict(), f.name)
    model_size = os.path.getsize(f.name) / 1024 / 1024  # MB
    print(f"Lightweight Transformer model size: {model_size:.2f} MB")

# 保存高效模型
with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
    torch.save(efficient_model.state_dict(), f.name)
    efficient_model_size = os.path.getsize(f.name) / 1024 / 1024  # MB
    print(f"Efficient Transformer model size: {efficient_model_size:.2f} MB")

print("\nAll tests completed successfully!")