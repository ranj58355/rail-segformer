import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import mit_b0, mit_b1, mit_b2, mit_b3, mit_b4, mit_b5

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        combined = torch.cat([avg_out, max_out], dim=1)
        attention = self.conv(combined)
        return x * attention

class MLP(nn.Module):
    """Linear Embedding"""
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)
    
    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x

class ConvModule(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=0, g=1, act=True):
        super(ConvModule, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        self.act = nn.ReLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))
    
    def fuseforward(self, x):
        return self.act(self.conv(x))

class SegFormerHead(nn.Module):
    """Modified SegFormer Head with Transposed Convolutions for Upsampling"""
    def __init__(self, num_classes=20, in_channels=[32, 64, 160, 256], 
                 embedding_dim=768, dropout_ratio=0.1, line_feat_dim=256):
        super(SegFormerHead, self).__init__()
        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels
        
        # MLP decoders
        self.linear_c4 = MLP(input_dim=c4_in_channels, embed_dim=embedding_dim)
        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)
        
        # Spatial Attention Module
        self.spatial_attention = SpatialAttention()
        
        # Transposed Convolution layers for upsampling
        self.upsample_c4 = self._make_up_conv(embedding_dim, num_upsample=3)
        self.upsample_c3 = self._make_up_conv(embedding_dim, num_upsample=2)
        self.upsample_c2 = self._make_up_conv(embedding_dim, num_upsample=1)
        
        # Feature fusion
        self.linear_fuse = ConvModule(c1=embedding_dim*4, c2=embedding_dim, k=1)
        
        # Line feature integration
        self.line_proj = nn.Linear(line_feat_dim, embedding_dim) if line_feat_dim > 0 else None
        
        # Final prediction
        self.linear_pred = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio)
    
    def _make_up_conv(self, channels, num_upsample):
        layers = []
        for _ in range(num_upsample):
            layers += [
                nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True)
            ]
        return nn.Sequential(*layers)
    
    def forward(self, inputs, line_feat=None):
        c1, c2, c3, c4 = inputs
        n = c4.shape[0]
        
        # Process each feature map with spatial attention and upsampling
        _c4 = self.linear_c4(c4).permute(0,2,1).reshape(n, -1, *c4.shape[-2:])
        _c4 = self.spatial_attention(_c4)
        _c4 = self.upsample_c4(_c4)
        
        _c3 = self.linear_c3(c3).permute(0,2,1).reshape(n, -1, *c3.shape[-2:])
        _c3 = self.spatial_attention(_c3)
        _c3 = self.upsample_c3(_c3)
        
        _c2 = self.linear_c2(c2).permute(0,2,1).reshape(n, -1, *c2.shape[-2:])
        _c2 = self.spatial_attention(_c2)
        _c2 = self.upsample_c2(_c2)
        
        _c1 = self.linear_c1(c1).permute(0,2,1).reshape(n, -1, *c1.shape[-2:])
        _c1 = self.spatial_attention(_c1)
        
        # Concatenate and fuse features
        _c = self.linear_fuse(torch.cat([_c4, _c3, _c2, _c1], dim=1))
        
        # Line feature integration
        if self.line_proj is not None and line_feat is not None:
            line_embed = self.line_proj(line_feat).view(n, -1, 1, 1).expand_as(_c)
            _c = _c + line_embed
        
        # Final prediction
        x = self.dropout(_c)
        x = self.linear_pred(x)
        return x

class SegFormer(nn.Module):
    def __init__(self, num_classes=21, phi='b0', pretrained=False, line_feat_dim=256):
        super(SegFormer, self).__init__()
        self.in_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512],
            'b2': [64, 128, 320, 512], 'b3': [64, 128, 320, 512],
            'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.embedding_dim = {
            'b0': 256, 'b1': 256, 'b2': 768,
            'b3': 768, 'b4': 768, 'b5': 768,
        }[phi]
        
        self.backbone = {
            'b0': mit_b0, 'b1': mit_b1, 'b2': mit_b2,
            'b3': mit_b3, 'b4': mit_b4, 'b5': mit_b5,
        }[phi](pretrained)
        
        self.decode_head = SegFormerHead(
            num_classes=num_classes,
            in_channels=self.in_channels,
            embedding_dim=self.embedding_dim,
            line_feat_dim=line_feat_dim
        )
    
    def forward(self, inputs, line_feat=None):
        H, W = inputs.size(2), inputs.size(3)
        features = self.backbone(inputs)
        x = self.decode_head(features, line_feat)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)
        return x