import torch
import torchvision as tv
from torch import nn
import math


def naive_init_module(mod):
    for m in mod.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
    return mod


class SpatialCrossAttention(nn.Module):

    def __init__(self, image_channels, bev_channels, num_heads=8):
        super(SpatialCrossAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = bev_channels // num_heads
        assert self.head_dim * num_heads == bev_channels, "bev_channels must be divisible by num_heads"

        self.to_q = nn.Conv2d(bev_channels, bev_channels, 1)
        self.to_k = nn.Conv2d(image_channels, bev_channels, 1)
        self.to_v = nn.Conv2d(image_channels, bev_channels, 1)
        self.scale = self.head_dim ** -0.5
        
        self.proj = nn.Conv2d(bev_channels, bev_channels, 1)
        self.norm = nn.GroupNorm(num_groups=min(32, bev_channels//4), num_channels=bev_channels)

    def forward(self, bev_feat, img_feat):
        
        B, C_bev, H_bev, W_bev = bev_feat.shape
        B, C_img, H_img, W_img = img_feat.shape
        
        Q = self.to_q(bev_feat).view(B, self.num_heads, self.head_dim, H_bev, W_bev)
        K = self.to_k(img_feat).view(B, self.num_heads, self.head_dim, H_img, W_img)
        V = self.to_v(img_feat).view(B, self.num_heads, self.head_dim, H_img, W_img)
        
        Q = Q.view(B, self.num_heads, self.head_dim, -1)  
        K = K.view(B, self.num_heads, self.head_dim, -1)  
        V = V.view(B, self.num_heads, self.head_dim, -1)          

        attn = torch.matmul(Q.permute(0, 1, 3, 2), K) * self.scale  # [B, num_heads, H_bev*W_bev, H_img*W_img]
        attn = torch.softmax(attn, dim=-1)
        
        out = torch.matmul(attn, V.permute(0, 1, 3, 2))  # [B, num_heads, H_bev*W_bev, head_dim]
        out = out.permute(0, 1, 3, 2).contiguous().view(B, C_bev, H_bev, W_bev)
        
        out = self.proj(out)
        out = self.norm(out + bev_feat)
        
        return out


class ConvTransformerBlock(nn.Module):
    def __init__(self, channels, num_heads=8, expansion=4, dropout=0.1):
        super(ConvTransformerBlock, self).__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        assert self.head_dim * num_heads == channels, "channels must be divisible by num_heads"
        
        self.self_attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )
        
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * expansion, 1),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels * expansion, channels, 1),
            nn.Dropout2d(dropout)
        )
        
        self.pos_encoding = nn.Parameter(torch.randn(1, channels, 1, 1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, C, H, W = x.shape
        
        x = x + self.pos_encoding
        x_reshaped = x.view(B, C, -1).permute(0, 2, 1)
        
        attn_out, _ = self.self_attention(x_reshaped, x_reshaped, x_reshaped)
        x_reshaped = self.norm1(x_reshaped + self.dropout(attn_out))
        x = x_reshaped.permute(0, 2, 1).view(B, C, H, W)

        ffn_out = self.ffn(x)
        x = x + ffn_out
        
        x_reshaped = x.view(B, C, -1).permute(0, 2, 1)
        x_reshaped = self.norm2(x_reshaped)
        x = x_reshaped.permute(0, 2, 1).view(B, C, H, W)
        
        return x


class ConvTransformerEncoder(nn.Module):
    def __init__(self, channels, num_layers=3, num_heads=8, expansion=4, dropout=0.1):
        super(ConvTransformerEncoder, self).__init__()
        
        self.layers = nn.ModuleList([
            ConvTransformerBlock(channels, num_heads, expansion, dropout)
            for _ in range(num_layers)
        ])
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class FCTransform_(nn.Module):
    def __init__(self, image_featmap_size, space_featmap_size):
        super(FCTransform_, self).__init__()
        ic, ih, iw = image_featmap_size  # (256, 16, 16)
        sc, sh, sw = space_featmap_size  # (128, 16, 32)
        self.image_featmap_size = image_featmap_size
        self.space_featmap_size = space_featmap_size
        self.fc_transform = nn.Sequential(
            nn.Linear(ih * iw, sh * sw),
            nn.ReLU(),
            nn.Linear(sh * sw, sh * sw),
            nn.ReLU()
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=ic, out_channels=sc, kernel_size=1, stride=1, bias=False),
            nn.GroupNorm(num_groups=min(32, sc//4), num_channels=sc),  
            nn.ReLU(), 
        )
        self.residual = Residual(
            module=nn.Sequential(
                nn.Conv2d(in_channels=sc, out_channels=sc, kernel_size=3, padding=1, stride=1, bias=False),
                nn.GroupNorm(num_groups=min(32, sc//4), num_channels=sc),  
            ))

    def forward(self, x):
        x = x.view(list(x.size()[:2]) + [self.image_featmap_size[1] * self.image_featmap_size[2], ])
        bev_view = self.fc_transform(x)
        bev_view = bev_view.view(list(bev_view.size()[:2]) + [self.space_featmap_size[1], self.space_featmap_size[2]])
        bev_view = self.conv1(bev_view)
        bev_view = self.residual(bev_view)
        return bev_view
    
class FeatureFusionModule(nn.Module):
    def __init__(self, channels):
        super(FeatureFusionModule, self).__init__()
        
        reduction = max(1, channels // 4)  
        
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, reduction, 1),
            nn.ReLU(),
            nn.Conv2d(reduction, channels * 2, 1),
            nn.Sigmoid()
        )
        
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        self.conv_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, channels//4), num_channels=channels),
            nn.ReLU()
        )

    def forward(self, cnn_feat, transformer_feat):
        fused = torch.cat([cnn_feat, transformer_feat], dim=1)
        
        ca = self.channel_attention(fused)
        ca_out = fused * ca
        
        avg_out = torch.mean(ca_out, dim=1, keepdim=True)
        max_out, _ = torch.max(ca_out, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(spatial_input)
        sa_out = ca_out * sa
        
        fused_feat = self.conv_fusion(sa_out)
        return fused_feat


class ConvTransformerBranch(nn.Module):
    def __init__(self, in_channels, out_channels, target_size, num_layers=3, num_heads=8):
        super(ConvTransformerBranch, self).__init__()
        self.target_size = target_size
        
        self.channel_adjust = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1),
            nn.GroupNorm(num_groups=min(32, out_channels//4), num_channels=out_channels),
            nn.ReLU()
        )
        
        self.transformer_encoder = ConvTransformerEncoder(
            channels=out_channels,
            num_layers=num_layers,
            num_heads=num_heads
        )
        
        self.spatial_adjust = nn.AdaptiveAvgPool2d(target_size)
        
    def forward(self, x):
        x = self.channel_adjust(x)
        x = self.transformer_encoder(x)
        x = self.spatial_adjust(x)
        
        return x
    
class DualBranchBEVFeatureExtraction(nn.Module):
    def __init__(self, image_featmap_size, space_featmap_size):
        super(DualBranchBEVFeatureExtraction, self).__init__()
        ic, ih, iw = image_featmap_size  
        sc, sh, sw = space_featmap_size  
        
        self.image_featmap_size = image_featmap_size
        self.space_featmap_size = space_featmap_size
        
        self.cnn_branch = nn.Sequential(
            nn.Conv2d(ic, sc, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, sc//4), num_channels=sc),
            nn.ReLU(),
            nn.Conv2d(sc, sc, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, sc//4), num_channels=sc),
            nn.ReLU()
        )
        
        self.transformer_branch = ConvTransformerBranch(ic, sc, (sh, sw))
        self.spatial_cross_attention = SpatialCrossAttention(sc, sc)
        self.feature_fusion = FeatureFusionModule(sc)

    def forward(self, x):
        B, C, H, W = x.size()
        cnn_feat = self.cnn_branch(x)
        
        transformer_feat = self.transformer_branch(x)  
        if cnn_feat.size()[-2:] != transformer_feat.size()[-2:]:
            cnn_feat = nn.functional.interpolate(cnn_feat, size=transformer_feat.size()[-2:], 
                                               mode='bilinear', align_corners=False) 
        attended_feat = self.spatial_cross_attention(cnn_feat, transformer_feat)  
        fused_feat = self.feature_fusion(cnn_feat, attended_feat) 
        return fused_feat


class HybridBEVFeatureExtraction(nn.Module):
    def __init__(self, image_featmap_size, space_featmap_size):
        super(HybridBEVFeatureExtraction, self).__init__()
        ic, ih, iw = image_featmap_size
        sc, sh, sw = space_featmap_size
        
        self.fc_transform = FCTransform_(image_featmap_size, (sc//2, sh, sw))
        self.dual_branch = DualBranchBEVFeatureExtraction(image_featmap_size, (sc//2, sh, sw))
        
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(sc, sc, 3, padding=1),  
            nn.GroupNorm(num_groups=min(32, sc//4), num_channels=sc),
            nn.ReLU()
        )

    def forward(self, x):
        fc_feat = self.fc_transform(x)
        dual_feat = self.dual_branch(x)
        fused_feat = torch.cat([fc_feat, dual_feat], dim=1)
        fused_feat = self.feature_fusion(fused_feat)
        return fused_feat


class InstanceEmbedding_offset_y_z(nn.Module):
    def __init__(self, ci, co=1):
        super(InstanceEmbedding_offset_y_z, self).__init__()
        self.neck_new = nn.Sequential(
            nn.Conv2d(ci, 128, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
            nn.ReLU(),
            nn.Conv2d(128, ci, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, ci//4), num_channels=ci),
            nn.ReLU(),
        )

        self.ms_new = nn.Sequential(
            nn.Conv2d(ci, 128, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 3, 1, 1, bias=True)
        )

        self.m_offset_new = nn.Sequential(
            nn.Conv2d(ci, 128, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 3, 1, 1, bias=True)
        )

        self.m_z = nn.Sequential(
            nn.Conv2d(ci, 128, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 3, 1, 1, bias=True)
        )

        self.me_new = nn.Sequential(
            nn.Conv2d(ci, 128, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
            nn.ReLU(),
            nn.Conv2d(64, co, 3, 1, 1, bias=True)
        )

        naive_init_module(self.ms_new)
        naive_init_module(self.me_new)
        naive_init_module(self.m_offset_new)
        naive_init_module(self.m_z)
        naive_init_module(self.neck_new)

    def forward(self, x):
        feat = self.neck_new(x)
        return self.ms_new(feat), self.me_new(feat), self.m_offset_new(feat), self.m_z(feat)


class InstanceEmbedding(nn.Module):
    def __init__(self, ci, co=1):
        super(InstanceEmbedding, self).__init__()
        self.neck = nn.Sequential(
            nn.Conv2d(ci, 128, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
            nn.ReLU(),
            nn.Conv2d(128, ci, 3, 1, 1, bias=False), 
            nn.GroupNorm(num_groups=min(32, ci//4), num_channels=ci),
            nn.ReLU(),
        )

        self.ms = nn.Sequential(
            nn.Conv2d(ci, 128, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 3, 1, 1, bias=True)
        )

        self.me = nn.Sequential(
            nn.Conv2d(ci, 128, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
            nn.ReLU(),
            nn.Conv2d(64, co, 3, 1, 1, bias=True)
        )

        naive_init_module(self.ms)
        naive_init_module(self.me)
        naive_init_module(self.neck)

    def forward(self, x):
        feat = self.neck(x)
        return self.ms(feat), self.me(feat)


class LaneHeadResidual_Instance_with_offset_z(nn.Module):
    def __init__(self, output_size, input_channel=256):
        super(LaneHeadResidual_Instance_with_offset_z, self).__init__()

        self.bev_up_new = nn.Sequential(
            nn.Upsample(scale_factor=2),
            Residual(
                module=nn.Sequential(
                    nn.Conv2d(input_channel, 64, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
                    nn.ReLU(),
                    nn.Dropout2d(p=0.2),
                    nn.Conv2d(64, 128, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
                ),
                downsample=nn.Conv2d(input_channel, 128, 1),
            ),
            nn.Upsample(size=output_size),
            Residual(
                module=nn.Sequential(
                    nn.Conv2d(128, 64, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
                    nn.ReLU(),
                    nn.Dropout2d(p=0.2),
                    nn.Conv2d(64, 64, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64), 
                ),
                downsample=nn.Conv2d(128, 64, 1),
            ),
        )
        self.head = InstanceEmbedding_offset_y_z(64, 2)
        naive_init_module(self.head)
        naive_init_module(self.bev_up_new)

    def forward(self, bev_x):
        bev_feat = self.bev_up_new(bev_x)
        return self.head(bev_feat)


class LaneHeadResidual_Instance(nn.Module):
    def __init__(self, output_size, input_channel=256):
        super(LaneHeadResidual_Instance, self).__init__()

        self.bev_up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            Residual(
                module=nn.Sequential(
                    nn.Conv2d(input_channel, 64, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64),
                    nn.ReLU(),
                    nn.Dropout2d(p=0.2),
                    nn.Conv2d(64, 128, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 128//4), num_channels=128),
                ),
                downsample=nn.Conv2d(input_channel, 128, 1),
            ),
            nn.Upsample(scale_factor=2),
            Residual(
                module=nn.Sequential(
                    nn.Conv2d(128, 64, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 64//4), num_channels=64), 
                    nn.ReLU(),
                    nn.Dropout2d(p=0.2),
                    nn.Conv2d(64, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32), 
                ),
                downsample=nn.Conv2d(128, 32, 1),
            ),
            nn.Upsample(size=output_size),
            Residual(
                module=nn.Sequential(
                    nn.Conv2d(32, 16, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 16//4), num_channels=16),
                    nn.ReLU(),
                    nn.Dropout2d(p=0.2),
                    nn.Conv2d(16, 32, 3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(32, 32//4), num_channels=32),
                )
            ),
        )

        self.head = InstanceEmbedding(32, 2)
        naive_init_module(self.head)
        naive_init_module(self.bev_up)

    def forward(self, bev_x):
        bev_feat = self.bev_up(bev_x)
        return self.head(bev_feat)


class Residual(nn.Module):
    def __init__(self, module, downsample=None):
        super(Residual, self).__init__()
        self.module = module
        self.downsample = downsample
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x
        out = self.module(x)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


class BEV_LaneDet(nn.Module):
    def __init__(self, bev_shape, output_2d_shape, train=True):
        super(BEV_LaneDet, self).__init__()
        self.bb = nn.Sequential(*list(tv.models.resnet34(pretrained=True).children())[:-2])

        self.down = naive_init_module(
            Residual(
                module=nn.Sequential(
                    nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(num_groups=min(32, 1024//4), num_channels=1024),
                    nn.ReLU(),
                    nn.Conv2d(1024, 1024, kernel_size=3, stride=1, padding=1),
                    nn.GroupNorm(num_groups=min(32, 1024//4), num_channels=1024)
                ),
                downsample=nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1),
            )
        )

        self.s32transformer = HybridBEVFeatureExtraction((512, 18, 32), (256, 25, 5))
        self.s64transformer = HybridBEVFeatureExtraction((1024, 9, 16), (256, 25, 5))
        
        self.lane_head = LaneHeadResidual_Instance_with_offset_z(bev_shape, input_channel=512)
        self.is_train = train
        if self.is_train:
            self.lane_head_2d = LaneHeadResidual_Instance(output_2d_shape, input_channel=512)

    def forward(self, img):
        img_s32 = self.bb(img)
        img_s64 = self.down(img_s32)
        bev_32 = self.s32transformer(img_s32)
        bev_64 = self.s64transformer(img_s64)
        
        bev = torch.cat([bev_64, bev_32], dim=1)
        if self.is_train:
            return self.lane_head(bev), self.lane_head_2d(img_s32)
        else:
            return self.lane_head(bev)