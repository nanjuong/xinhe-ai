import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Union
import numpy as np

class TextEncoder(nn.Module):
    """文本编码器 - 处理文本输入"""
    def __init__(self, vocab_size: int = 30000, dim: int = 512, max_length: int = 512):
        super().__init__()
        self.dim = dim
        self.max_length = max_length
        
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.position_embedding = nn.Embedding(max_length, dim)
        
        # 文本特征提取器
        self.text_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=8, batch_first=True),
            num_layers=6
        )
        
        # 语义压缩器
        self.semantic_compressor = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim)
        )
    
    def forward(self, text_tokens: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len = text_tokens.shape
        
        # 位置编码
        positions = torch.arange(seq_len, device=text_tokens.device).unsqueeze(0)
        
        # 嵌入
        x = self.token_embedding(text_tokens) + self.position_embedding(positions)
        
        # Transformer编码
        if attention_mask is not None:
            # 转换mask格式
            mask = attention_mask.unsqueeze(1).unsqueeze(2)
            mask = (1.0 - mask) * -10000.0
        else:
            mask = None
        
        x = self.text_transformer(x, src_key_padding_mask=attention_mask)
        
        # 语义压缩
        x = self.semantic_compressor(x)
        
        return x

class ImageEncoder(nn.Module):
    """图像编码器 - 处理图像输入"""
    def __init__(self, dim: int = 512, image_size: int = 224, patch_size: int = 16):
        super().__init__()
        self.dim = dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        
        # Patch嵌入
        self.patch_embedding = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        
        # 位置嵌入
        self.position_embedding = nn.Parameter(torch.randn(1, self.num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        
        # 视觉Transformer
        self.vision_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=8, batch_first=True),
            num_layers=6
        )
        
        # 视觉特征提取器
        self.visual_feature_extractor = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.shape[0]
        
        # Patch嵌入
        x = self.patch_embedding(images)  # [batch, dim, h', w']
        x = x.flatten(2).transpose(1, 2)  # [batch, num_patches, dim]
        
        # 添加CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # 添加位置编码
        x = x + self.position_embedding
        
        # Transformer编码
        x = self.vision_transformer(x)
        
        # 提取视觉特征
        x = self.visual_feature_extractor(x)
        
        return x

class AudioEncoder(nn.Module):
    """音频编码器 - 处理音频输入"""
    def __init__(self, dim: int = 512, sample_rate: int = 16000, n_mels: int = 80):
        super().__init__()
        self.dim = dim
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        
        # 频谱特征提取
        self.spectral_features = nn.Sequential(
            nn.Conv1d(n_mels, dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(dim // 2),
            nn.ReLU(),
            nn.Conv1d(dim // 2, dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(dim),
            nn.ReLU()
        )
        
        # 时序建模
        self.temporal_modeling = nn.LSTM(
            dim, dim, 
            num_layers=2, 
            batch_first=True,
            bidirectional=True,
            dropout=0.1
        )
        
        # 音频特征融合
        self.audio_fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU()
        )
    
    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        # audio_features: [batch, n_mels, time_steps]
        
        # 频谱特征提取
        x = self.spectral_features(audio_features)
        x = x.transpose(1, 2)  # [batch, time_steps, dim]
        
        # 时序建模
        x, _ = self.temporal_modeling(x)
        
        # 特征融合
        x = self.audio_fusion(x)
        
        return x

class TemporalEncoder(nn.Module):
    """时序编码器 - 处理时间序列数据"""
    def __init__(self, input_dim: int = 10, dim: int = 512):
        super().__init__()
        self.dim = dim
        
        # 时序特征提取
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(input_dim, dim // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(dim // 2),
            nn.ReLU(),
            nn.Conv1d(dim // 2, dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(dim),
            nn.ReLU()
        )
        
        # 时序注意力
        self.temporal_attention = nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
        
        # 趋势提取器
        self.trend_extractor = nn.LSTM(
            dim, dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
    
    def forward(self, temporal_data: torch.Tensor) -> torch.Tensor:
        # temporal_data: [batch, time_steps, input_dim]
        
        # 时序卷积
        x = temporal_data.transpose(1, 2)  # [batch, input_dim, time_steps]
        x = self.temporal_conv(x)
        x = x.transpose(1, 2)  # [batch, time_steps, dim]
        
        # 时序注意力
        x, _ = self.temporal_attention(x, x, x)
        
        # 趋势提取
        x, _ = self.trend_extractor(x)
        
        return x

class CrossModalFusion(nn.Module):
    """跨模态融合 - 融合不同模态的信息"""
    def __init__(self, dim: int = 512, num_modalities: int = 4):
        super().__init__()
        self.dim = dim
        self.num_modalities = num_modalities
        
        # 模态间注意力
        self.cross_attention = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
            for _ in range(num_modalities)
        ])
        
        # 模态门控
        self.modality_gates = nn.Sequential(
            nn.Linear(dim * num_modalities, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, num_modalities),
            nn.Softmax(dim=-1)
        )
        
        # 融合层
        self.fusion_layer = nn.Sequential(
            nn.Linear(dim * num_modalities, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * 2, dim)
        )
        
        # 模态对齐
        self.modality_alignment = nn.Linear(dim, dim)
    
    def forward(self, modalities: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            modalities: 包含不同模态特征的字典
        Returns:
            融合后的特征
        """
        # 收集所有模态
        modal_features = []
        modal_keys = list(modalities.keys())
        
        for key in modal_keys:
            feat = modalities[key]
            # 统一序列长度
            if feat.dim() == 3:
                feat = feat.mean(dim=1)  # [batch, dim]
            modal_features.append(feat)
        
        # 对齐模态特征
        aligned_features = [self.modality_alignment(f) for f in modal_features]
        
        # 计算模态门控权重
        concat_features = torch.cat(aligned_features, dim=-1)
        gate_weights = self.modality_gates(concat_features)  # [batch, num_modalities]
        
        # 应用门控
        gated_features = []
        for i, feat in enumerate(aligned_features):
            weight = gate_weights[:, i:i+1]  # [batch, 1]
            gated_features.append(feat * weight)
        
        # 融合所有模态
        fused = torch.cat(gated_features, dim=-1)
        output = self.fusion_layer(fused)
        
        return output

class MultimodalXingHe(nn.Module):
    """星河多模态AI - 统一处理文本、图像、音频和时序数据"""
    def __init__(
        self,
        text_vocab_size: int = 30000,
        image_size: int = 224,
        audio_sample_rate: int = 16000,
        temporal_input_dim: int = 10,
        dim: int = 512,
        num_classes: int = 1000
    ):
        super().__init__()
        self.dim = dim
        
        # 各模态编码器
        self.text_encoder = TextEncoder(text_vocab_size, dim)
        self.image_encoder = ImageEncoder(dim, image_size)
        self.audio_encoder = AudioEncoder(dim, audio_sample_rate)
        self.temporal_encoder = TemporalEncoder(temporal_input_dim, dim)
        
        # 跨模态融合
        self.cross_modal_fusion = CrossModalFusion(dim, num_modalities=4)
        
        # 多模态理解层
        self.multimodal_understanding = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=8, batch_first=True),
            num_layers=4
        )
        
        # 输出头
        self.classification_head = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim // 2, num_classes)
        )
        
        # 模态缺失处理
        self.modality_dropout = nn.Dropout(0.1)
    
    def forward(
        self,
        text: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
        image: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        temporal: Optional[torch.Tensor] = None,
        missing_modalities: Optional[List[str]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            text: 文本token [batch, seq_len]
            text_mask: 文本mask [batch, seq_len]
            image: 图像 [batch, 3, H, W]
            audio: 音频特征 [batch, n_mels, time_steps]
            temporal: 时序数据 [batch, time_steps, features]
            missing_modalities: 缺失的模态列表
        
        Returns:
            包含各种输出的字典
        """
        modalities = {}
        
        # 文本编码
        if text is not None and 'text' not in (missing_modalities or []):
            text_features = self.text_encoder(text, text_mask)
            modalities['text'] = text_features.mean(dim=1)  # [batch, dim]
        
        # 图像编码
        if image is not None and 'image' not in (missing_modalities or []):
            image_features = self.image_encoder(image)
            modalities['image'] = image_features[:, 0]  # CLS token [batch, dim]
        
        # 音频编码
        if audio is not None and 'audio' not in (missing_modalities or []):
            audio_features = self.audio_encoder(audio)
            modalities['audio'] = audio_features.mean(dim=1)  # [batch, dim]
        
        # 时序编码
        if temporal is not None and 'temporal' not in (missing_modalities or []):
            temporal_features = self.temporal_encoder(temporal)
            modalities['temporal'] = temporal_features[:, -1]  # 最后时刻 [batch, dim]
        
        # 如果没有提供任何模态，返回错误
        if not modalities:
            raise ValueError("At least one modality must be provided")
        
        # 跨模态融合
        fused_features = self.cross_modal_fusion(modalities)
        
        # 多模态理解
        understanding_input = fused_features.unsqueeze(1)  # [batch, 1, dim]
        understood_features = self.multimodal_understanding(understanding_input)
        understood_features = understood_features.squeeze(1)  # [batch, dim]
        
        # 分类
        logits = self.classification_head(understood_features)
        
        return {
            'logits': logits,
            'fused_features': fused_features,
            'modalities': modalities,
            'understood_features': understood_features
        }
    
    def encode_modality(self, modality_type: str, data: torch.Tensor) -> torch.Tensor:
        """编码单个模态"""
        if modality_type == 'text':
            return self.text_encoder(data).mean(dim=1)
        elif modality_type == 'image':
            return self.image_encoder(data)[:, 0]
        elif modality_type == 'audio':
            return self.audio_encoder(data).mean(dim=1)
        elif modality_type == 'temporal':
            return self.temporal_encoder(data)[:, -1]
        else:
            raise ValueError(f"Unknown modality type: {modality_type}")

class ModalityTranslator(nn.Module):
    """模态翻译器 - 在不同模态之间进行转换"""
    def __init__(self, dim: int = 512):
        super().__init__()
        self.dim = dim
        
        # 文本到图像
        self.text_to_image = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
        # 图像到文本
        self.image_to_text = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
        # 音频到文本
        self.audio_to_text = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )
        
        # 通用翻译器
        self.universal_translator = nn.Transformer(
            d_model=dim,
            nhead=8,
            num_encoder_layers=3,
            num_decoder_layers=3,
            batch_first=True
        )
    
    def translate(
        self,
        source_features: torch.Tensor,
        source_modality: str,
        target_modality: str
    ) -> torch.Tensor:
        """在不同模态之间翻译特征"""
        
        # 使用特定的翻译器
        if source_modality == 'text' and target_modality == 'image':
            return self.text_to_image(source_features)
        elif source_modality == 'image' and target_modality == 'text':
            return self.image_to_text(source_features)
        elif source_modality == 'audio' and target_modality == 'text':
            return self.audio_to_text(source_features)
        else:
            # 使用通用翻译器
            return self.universal_translator(
                source_features.unsqueeze(1),
                source_features.unsqueeze(1)
            ).squeeze(1)