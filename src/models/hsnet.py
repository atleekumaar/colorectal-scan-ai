"""
HSNet: Hybrid Semantic Network for Polyp Segmentation (Zhang et al., CIBM 2022).
Backbone: PVTv2-B2 via timm (features_only=True -> [64, 128, 320, 512]).
Decoder: Hybrid Semantic Complementary (HSC) + Cross-Semantic Attention (CSA)
         + Multi-Scale Prediction fusion.
Input: (B, 3, 256, 256) -> Output: (B, 1, 256, 256) raw logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class BasicConv2d(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv2d(
            in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_planes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class Bottleneck(nn.Module):
    def __init__(self, in_planes: int, out_planes: int):
        super().__init__()
        self.map = nn.Conv2d(in_planes, out_planes, kernel_size=1, padding=0, bias=False)
        self.conv0 = nn.Conv2d(in_planes, out_planes // 4, kernel_size=1, padding=0, bias=False)
        self.conv1 = nn.Conv2d(out_planes // 4, out_planes // 4, kernel_size=3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_planes // 4, out_planes, kernel_size=1, padding=0, bias=False)
        self.bn0 = nn.BatchNorm2d(out_planes // 4)
        self.bn1 = nn.BatchNorm2d(out_planes // 4)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.bn_map = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ = self.bn_map(self.map(x))
        x = self.relu(self.bn0(self.conv0(x)))
        x = self.relu(self.bn1(self.conv1(x)))
        return self.relu(x_ + self.bn2(self.conv2(x)))


class LinearEcaBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=5, padding=2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avgpool(x)
        y = self.conv1d(y.squeeze(-1).transpose(-1, -2))
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return y.expand_as(x)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 3, stride: int = 1, in_chans: int = 3, embed_dim: int = 64):
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=stride, padding=patch_size // 2
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor):
        x = self.proj(x)
        _, _, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, h, w


class DWConvMulti(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, c = x.shape
        x = x.transpose(1, 2).view(b, c, h, w)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int = None, drop: float = 0.0):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConvMulti(hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x), h, w)))
        return self.drop(self.fc2(x))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 1):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, dim * 2, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, h: int, w: int):
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(x).reshape(b, -1, 2, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(x), q, k


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 1, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = CrossAttention(dim, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, h: int, w: int):
        msa, q, k = self.attn(self.norm1(x), h, w)
        x = x + msa
        x = x + self.mlp(self.norm2(x), h, w)
        return x, q, k


class HybridAttention(nn.Module):
    def __init__(self, in_planes: int, out_planes: int):
        super().__init__()
        self.eca = LinearEcaBlock()
        self.conv = BasicConv2d(in_planes // 2, out_planes // 2, 3, 1, 1)
        self.down_c = BasicConv2d(out_planes // 2, 1, 3, 1, padding=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        x_t, x_c = torch.split(x, c // 2, dim=1)
        sa = self.sigmoid(self.down_c(x_c))
        gc = self.eca(x_t)
        x_c = self.conv(x_c) * gc
        x_t = x_t * sa
        return torch.cat((x_t, x_c), dim=1)


class HybridSemantic(nn.Module):
    def __init__(self, in_planes: int, out_planes: int):
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(patch_size=3, stride=1, in_chans=in_planes, embed_dim=out_planes)
        self.block = TransformerBlock(dim=out_planes)
        self.norm = nn.LayerNorm(out_planes)
        self.gc = LinearEcaBlock()
        self.conv = Bottleneck(in_planes, out_planes)
        self.down_c = BasicConv2d(out_planes, 1, 3, 1, padding=1)
        self.sigmoid = nn.Sigmoid()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        x_t, h, w = self.patch_embed(x)
        x_t, q, _ = self.block(x_t, h, w)
        x_t = self.norm(x_t).reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()
        q_map = q.reshape(b, h, w, -1).permute(0, 3, 1, 2).contiguous()
        atten = q_map * q_map
        x_t = x_t * self.gc(atten) * self.sigmoid(self.down_c(atten))
        x_c = self.conv(x)
        return self.upsample(x_t * x_c)


class HSNetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.transferlayer = BasicConv2d(512, 512, 1, padding=0)
        self.hs0 = HybridSemantic(512, 320)
        self.hs1 = HybridSemantic(320, 128)
        self.hs2 = HybridSemantic(128, 64)
        self.hb1 = HybridAttention(320, 320)
        self.hb2 = HybridAttention(128, 128)
        self.hb3 = HybridAttention(64, 64)

    def forward(self, feats):
        x1, x2, x3, x4 = feats
        x_4 = self.transferlayer(x4)
        x_3 = self.hs0(x_4) * self.hb1(x3)
        x_2 = self.hs1(x_3) * self.hb2(x2)
        x_1 = self.hs2(x_2) * self.hb3(x1)
        return x_1, x_2, x_3, x_4


class HSNet(nn.Module):
    """
    Hybrid Semantic Network (HSNet) with PVTv2-B2 backbone.
    Returns fused multi-scale logit map of shape (B, 1, H, W).
    """
    def __init__(self, pretrained: bool = True, out_channels: int = 1):
        super().__init__()
        self.backbone = timm.create_model(
            "pvt_v2_b2",
            pretrained=pretrained,
            features_only=True
        )
        self.decoder = HSNetDecoder()
        self.out1 = nn.Conv2d(64, out_channels, 1)
        self.out2 = nn.Conv2d(128, out_channels, 1)
        self.out3 = nn.Conv2d(320, out_channels, 1)
        self.out4 = nn.Conv2d(512, out_channels, 1)

        self.pooling = nn.AdaptiveAvgPool2d(1)
        self.dc1 = nn.Sequential(nn.Conv2d(64, 64, 1), nn.BatchNorm2d(64))
        self.dc2 = nn.Sequential(nn.Conv2d(128, 64, 1), nn.BatchNorm2d(64))
        self.dc3 = nn.Sequential(nn.Conv2d(320, 64, 1), nn.BatchNorm2d(64))
        self.dc4 = nn.Sequential(nn.Conv2d(512, 64, 1), nn.BatchNorm2d(64))
        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 4)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]
        feats = self.backbone(x)
        x1, x2, x3, x4 = self.decoder(feats)

        b = x1.shape[0]
        y = (
            self.pooling(self.dc1(x1))
            + self.pooling(self.dc2(x2))
            + self.pooling(self.dc3(x3))
            + self.pooling(self.dc4(x4))
        )
        coeff = self.sigmoid(self.fc2(self.relu(self.fc1(y.reshape(b, -1)))))

        p1 = F.interpolate(self.out1(x1) * coeff[:, 0].view(b, 1, 1, 1), size=input_size, mode="bilinear", align_corners=False)
        p2 = F.interpolate(self.out2(x2) * coeff[:, 1].view(b, 1, 1, 1), size=input_size, mode="bilinear", align_corners=False)
        p3 = F.interpolate(self.out3(x3) * coeff[:, 2].view(b, 1, 1, 1), size=input_size, mode="bilinear", align_corners=False)
        p4 = F.interpolate(self.out4(x4) * coeff[:, 3].view(b, 1, 1, 1), size=input_size, mode="bilinear", align_corners=False)

        return p1 + p2 + p3 + p4
