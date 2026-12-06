import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(0.1),
        )
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.1, batch_first=True)

    def forward(self, x):
        y = self.norm1(x)
        out1, _ = self.attn(y, y, y)
        x = x + out1
        z = self.norm2(x)
        out2 = self.fc(z)
        x = x + out2
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, num_transformer_layers):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(384, 1536, 6) for _ in range(num_transformer_layers)
        ])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class ViT(nn.Module):
    def __init__(self, embed_dim=384, patch_size=16, image_size=224):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        num_patches = (image_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(
            in_channels=3, out_channels=embed_dim,
            kernel_size=patch_size, stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.TransformerEncoder = TransformerEncoder(num_transformer_layers=12)
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _interpolate_pos_embed(self, h, w):
        N = self.pos_embed.shape[1] - 1
        if N == h * w:
            return self.pos_embed

        cls_pos   = self.pos_embed[:, :1, :]
        patch_pos = self.pos_embed[:, 1:, :]
        orig_size = int(math.sqrt(N))
        dim = patch_pos.shape[-1]

        patch_pos = patch_pos.reshape(1, orig_size, orig_size, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(h, w), mode='bicubic', align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h * w, dim)

        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        h, w = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self._interpolate_pos_embed(h, w)

        x = self.TransformerEncoder(x)
        x = self.norm(x)
        return x

    def get_cls_token(self, x):
        return self.forward(x)[:, 0]

    def get_patch_tokens(self, x):
        return self.forward(x)[:, 1:]
