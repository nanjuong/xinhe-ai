import torch
import torch.nn as nn
import torch.nn.functional as F

class LowRankAttention(nn.Module):
    def __init__(self, d_model, num_heads, rank=16, dropout=0.1):
        super(LowRankAttention, self).__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.rank = rank
        self.W_q = nn.Linear(d_model, rank)
        self.W_k = nn.Linear(d_model, rank)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        q = self.W_q(q).view(batch_size, -1, self.num_heads, self.rank // self.num_heads).transpose(1, 2)
        k = self.W_k(k).view(batch_size, -1, self.num_heads, self.rank // self.num_heads).transpose(1, 2)
        v = self.W_v(v).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.rank // self.num_heads, dtype=torch.float32))
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        output = self.W_o(output)
        return output

class DistilledTransformer(nn.Module):
    def __init__(self, student, teacher):
        super(DistilledTransformer, self).__init__()
        self.student = student
        self.teacher = teacher
        self.teacher.eval()
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        student_output = self.student(src, tgt, src_mask, tgt_mask)
        with torch.no_grad():
            teacher_output = self.teacher(src, tgt, src_mask, tgt_mask)
        return student_output, teacher_output

class QuantizedLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super(QuantizedLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
    
    def forward(self, x):
        quantized_weight = torch.quantize_per_tensor(self.weight, 0.1, 0, torch.quint8)
        quantized_bias = torch.quantize_per_tensor(self.bias, 0.1, 0, torch.quint8)
        x = F.linear(x, quantized_weight.dequantize(), quantized_bias.dequantize())
        return x

class PrunedTransformer(nn.Module):
    def __init__(self, original_model, pruning_rate=0.3):
        super(PrunedTransformer, self).__init__()
        self.model = original_model
        self.prune(pruning_rate)
    
    def prune(self, pruning_rate):
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                mask = torch.rand_like(module.weight) > pruning_rate
                module.weight.data *= mask
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        return self.model(src, tgt, src_mask, tgt_mask)

class EfficientTransformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=32, num_heads=1, num_layers=1, d_ff=64, dropout=0.1):
        super(EfficientTransformer, self).__init__()
        self.encoder_embedding = nn.Embedding(src_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model)
        self.encoder_layers = nn.ModuleList([EfficientEncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([EfficientDecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        src_emb = self.dropout(self.positional_encoding(self.encoder_embedding(src)))
        tgt_emb = self.dropout(self.positional_encoding(self.decoder_embedding(tgt)))
        enc_output = src_emb
        for layer in self.encoder_layers:
            enc_output = layer(enc_output, src_mask)
        dec_output = tgt_emb
        for layer in self.decoder_layers:
            dec_output = layer(dec_output, enc_output, src_mask, tgt_mask)
        output = self.fc_out(dec_output)
        return output

class EfficientEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EfficientEncoderLayer, self).__init__()
        self.self_attn = LowRankAttention(d_model, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

class EfficientDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super(EfficientDecoderLayer, self).__init__()
        self.self_attn = LowRankAttention(d_model, num_heads)
        self.cross_attn = LowRankAttention(d_model, num_heads)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        attn_output = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x