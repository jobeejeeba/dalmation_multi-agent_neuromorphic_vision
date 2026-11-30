
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import CLIPVisionModel

class PulvinarCrossAttentionHub(nn.Module):
    """
    Biologically inspired Pulvinar routing agent:
    Uses top-down Prefrontal prior guidance as Query to dynamically gate
    and weight bottom-up sensory Keys/Values.
    """
    def __init__(self, embed_dim=256, num_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.gate_dense = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, prefrontal_q, sensory_kv):
        attn_out, _ = self.cross_attn(query=prefrontal_q, key=sensory_kv, value=sensory_kv)
        gate = self.gate_dense(prefrontal_q)
        fused = self.norm(sensory_kv + (gate * attn_out))
        return fused

class Neuromorphic4StreamNet(nn.Module):
    def __init__(self, clip_model_name="openai/clip-vit-base-patch32"):
        super().__init__()
        # 1. Ventral Stream (ResNet-50 Texture)
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.v_conv1 = resnet.conv1
        self.v_bn1 = resnet.bn1
        self.v_relu = resnet.relu
        self.v_maxpool = resnet.maxpool
        self.v_layer1 = resnet.layer1
        self.v_layer2 = resnet.layer2
        self.v_layer3 = resnet.layer3
        self.v_layer4 = resnet.layer4

        # 2. Dorsal Stream (Patch Spatial Geometry)
        self.dorsal_proj = nn.Sequential(
            nn.Conv2d(2048, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # 3. Prefrontal Stream (Frozen Foundation Prior)
        self.clip_encoder = CLIPVisionModel.from_pretrained(clip_model_name)
        for p in self.clip_encoder.parameters():
            p.requires_grad = False
        self.clip_proj = nn.Linear(768, 256)

        # 4. Pulvinar Routing Hub
        self.pulvinar_hub = PulvinarCrossAttentionHub(embed_dim=256, num_heads=4)

        # Fusion Decoder & Prediction Head
        self.channel_reduce = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.up_c3 = nn.Sequential(
            nn.Conv2d(256 + 1024, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.up_c2 = nn.Sequential(
            nn.Conv2d(256 + 512, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.up_c1 = nn.Sequential(
            nn.Conv2d(128 + 256, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.head = nn.Sequential(
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 1, kernel_size=1)
        )

    def forward(self, x, ablate_prefrontal=False, ablate_pulvinar=False):
        B, C, H, W = x.shape

        # Ventral Stream Pass
        vx = self.v_relu(self.v_bn1(self.v_conv1(x)))
        vx = self.v_maxpool(vx)
        c1 = self.v_layer1(vx)
        c2 = self.v_layer2(c1)
        c3 = self.v_layer3(c2)
        c4 = self.v_layer4(c3)

        # Dorsal Stream Pass
        d_feat = self.dorsal_proj(c4)
        d_tokens = d_feat.flatten(2).permute(0, 2, 1)

        # Pulvinar Cross-Attention Routing & Lesion Toggles
        if ablate_prefrontal:
            fused_tokens = d_tokens
        else:
            with torch.no_grad():
                clip_input = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
                clip_out = self.clip_encoder(pixel_values=clip_input).last_hidden_state

            p_tokens = self.clip_proj(clip_out[:, 1:, :])
            p_tokens_spatial = p_tokens.permute(0, 2, 1).view(B, 256, 7, 7)
            p_tokens_aligned = F.interpolate(p_tokens_spatial, size=(11, 11), mode='bilinear', align_corners=False)
            p_tokens_aligned = p_tokens_aligned.flatten(2).permute(0, 2, 1)

            if ablate_pulvinar:
                fused_tokens = d_tokens + p_tokens_aligned
            else:
                fused_tokens = self.pulvinar_hub(prefrontal_q=p_tokens_aligned, sensory_kv=d_tokens)

        fused_map = fused_tokens.permute(0, 2, 1).view(B, 256, 11, 11)
        fused_map = self.channel_reduce(fused_map)

        # Multi-scale Decoder Pass
        d3 = F.interpolate(fused_map, size=c3.shape[2:], mode='bilinear', align_corners=True)
        d3 = self.up_c3(torch.cat([d3, c3], dim=1))

        d2 = F.interpolate(d3, size=c2.shape[2:], mode='bilinear', align_corners=True)
        d2 = self.up_c2(torch.cat([d2, c2], dim=1))

        d1 = F.interpolate(d2, size=c1.shape[2:], mode='bilinear', align_corners=True)
        d1 = self.up_c1(torch.cat([d1, c1], dim=1))

        out = self.head(d1)
        return out
