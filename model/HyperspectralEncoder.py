import torch
import torch.nn as nn
import numpy as np
from einops import rearrange


class HyperspectralTransformerEncoder(nn.Module):
    """
    改进的高光谱特征提取器 - 平衡性能和复杂度
    """
    def __init__(self, 
                 spectral_size=100,
                 patch_size=13,
                 dim=64,
                 dropout=0.0):
        super(HyperspectralTransformerEncoder, self).__init__()
        
        self.spectral_size = spectral_size
        self.patch_size = patch_size
        self.dim = dim
        
        # 多层卷积特征提取 - 逐步降维
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(spectral_size, dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim * 2),
            nn.ReLU(),
        )
        
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
        )
        
        # 残差连接的卷积块
        self.residual_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.ReLU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
        )
        
        # 1x1卷积用于残差匹配
        self.shortcut = nn.Identity()
        
        # 空间注意力 - 轻量级
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 全局平均池化和最大池化
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(),
        )
        
        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        """
        前向传播
        
        输入:
            x: (batch_size, spectral_bands, height, width)
        
        输出:
            features: (batch_size, dim)
        """
        # 第一层卷积
        x = self.conv_block1(x)  # (b, dim*2, h, w)
        
        # 第二层卷积
        x = self.conv_block2(x)  # (b, dim, h, w)
        
        # 残差块
        identity = self.shortcut(x)
        residual = self.residual_conv(x)
        x = torch.relu(residual + identity)  # (b, dim, h, w)
        
        # 空间注意力
        attention = self.spatial_attention(x)  # (b, 1, h, w)
        x = x * attention  # (b, dim, h, w)
        
        # 双路池化
        avg_feat = self.avgpool(x).view(x.size(0), -1)  # (b, dim)
        max_feat = self.maxpool(x).view(x.size(0), -1)  # (b, dim)
        
        # 特征融合
        x = torch.cat([avg_feat, max_feat], dim=1)  # (b, dim*2)
        x = self.fusion(x)  # (b, dim)
        
        # Dropout
        x = self.dropout(x)
        
        return x


class WordEmbTransformers(nn.Module):
    """文本嵌入转换器"""
    def __init__(self, feature_dim, dropout):
        super(WordEmbTransformers, self).__init__()
        self.feature_dim = feature_dim
        self.dropout = dropout
        self.fc = nn.Sequential(
            nn.Linear(in_features=768, out_features=128, bias=True),
            nn.ReLU(),
            nn.Dropout(p=self.dropout),
            nn.Linear(in_features=128, out_features=self.feature_dim, bias=True)
        )

    def forward(self, x):
        x = self.fc(x)
        return x


class Encoder(nn.Module):
    """
    统一的编码器接口
    
    参数:
        n_dimension: 输入光谱波段数
        patch_size: 空间patch大小
        emb_size: 输出特征维度
        dropout: Dropout率
    """
    def __init__(self, n_dimension, patch_size, emb_size, dropout=0.5):
        super(Encoder, self).__init__()
        self.n_dimension = n_dimension
        self.patch_size = patch_size
        self.emb_size = emb_size
        self.dropout = dropout

        # 使用改进的HyperspectralTransformerEncoder
        self.hyperspectral_encoder = HyperspectralTransformerEncoder(
            spectral_size=n_dimension,
            patch_size=patch_size,
            dim=emb_size,
            dropout=dropout
        )
        
        # 文本嵌入转换器
        self.word_emb_transformers = WordEmbTransformers(
            feature_dim=self.emb_size, 
            dropout=self.dropout
        )

    def forward(self, x, semantic_feature="", s_or_q="query"):
        """
        前向传播
        
        参数:
            x: 输入高光谱数据 (batch_size, spectral_bands, height, width)
            semantic_feature: 语义特征 (仅support set使用)
            s_or_q: "support" 或 "query"
        
        返回:
            - query模式: spatial_spectral_fusion_feature
            - support模式: (spatial_spectral_fusion_feature, semantic_feature)
        """
        # 使用HyperspectralTransformerEncoder提取特征
        spatial_spectral_fusion_feature = self.hyperspectral_encoder(x)

        # support set: 同时返回视觉特征和语义特征
        if s_or_q == "support":
            semantic_feature = self.word_emb_transformers(semantic_feature)
            return spatial_spectral_fusion_feature, semantic_feature
        
        # query set: 只返回视觉特征
        return spatial_spectral_fusion_feature


if __name__ == '__main__':
    from torchinfo import summary
    
    # 测试新的Encoder
    encoder = Encoder(n_dimension=100, patch_size=13, emb_size=128, dropout=0.3)
    print(encoder)
    summary(encoder, input_size=(16, 100, 13, 13))
