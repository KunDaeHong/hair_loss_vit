import torch as torch
import torch.nn as nn
from .encoder import Encoder

import numpy as np

class VisionTransformer(nn.Module):
    def __init__(self, in_channels = 3, num_encoders = 6, embed_size = 768, img_size=(128, 128), patch_size = 16, num_classes=10, num_heads=4):
        super().__init__()
        self.img_size = img_size     #이미지 사이즈
        self.patch_size = patch_size #커널 사이즈
        self.num_tokens = (img_size[0]*img_size[1])//(patch_size**2) # 64정도가 나오게 됨. patch_size = 커널 사이즈
        self.class_token = nn.Parameter(torch.randn((embed_size,)) * 0.02)
        # self.patch_embedding = nn.Linear(in_channels*patch_size**2, embed_size)
        self.patch_embedding = nn.Conv2d(3, 768, self.patch_size, self.patch_size) # 768개의 배열 안 3개(RGB)가 있고 각 색상마다 패치사이즈 만큼 존재하며 stride를 패치사이즈 만큼 주는 이유는 x는 linear이기 때문임.
        self.pos_embedding = nn.Parameter(torch.randn(self.num_tokens + 1, embed_size) * 0.02)
        self.encoders = nn.ModuleList([
            Encoder(embed_size=embed_size, num_heads=num_heads) for _ in range(num_encoders)
        ])

        self.mlp_head_list = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(embed_size),
                nn.Linear(embed_size, num_classes)
            ) for _ in range(num_encoders)
        ])
    
    def forward(self, x: torch.Tensor): # x는 [batch_size, channels, width, height]
        # batch_size, channel_size = x.shape[:2]
        # patches = x.unfold(2, self.patch_size, self.patch_size).unfold(3, self.patch_size, self.patch_size)
        # patches = patches.contiguous().view(x.size(0), -1, channel_size * self.patch_size * self.patch_size)
        # x = self.patch_embedding(patches)
        batch_size = x.shape[0]
        x = self.patch_embedding(x)
        x = x.flatten(2).transpose(1, 2)
        class_token = self.class_token.unsqueeze(0).repeat(batch_size, 1, 1)
        x = torch.cat([class_token, x], dim=1)
        x = x + self.pos_embedding.unsqueeze(0)

        output = []
        
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            first_class_token = x[:, 0]
            output.append(self.mlp_head_list[i](first_class_token))

        return output




