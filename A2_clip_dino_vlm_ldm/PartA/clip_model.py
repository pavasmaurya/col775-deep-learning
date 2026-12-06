import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1, ffn_dim=2048):
        super().__init__() 
        
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True 
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        norm1 = self.norm1(x)
        
        attn_output, attn_weights = self.attention(
            norm1, norm1, norm1, 
            attn_mask=attn_mask, 
            key_padding_mask=key_padding_mask,
            need_weights=False
        )
        
        x = x + self.dropout1(attn_output)
        
        norm2 = self.norm2(x)
        ffn_output = self.ffn(norm2)
        
        x = x + self.dropout2(ffn_output)
        
        return x

class TextEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=384, num_heads=6, num_layers=6, ffn_dim=1536, max_seq_len=77, proj_dim=512, padding_idx=0, dropout=0.1):
        super().__init__()
        self.padding_idx = padding_idx
        
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.positional_embedding = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout, ffn_dim) for _ in range(num_layers)
        ])
        self.ln_final = nn.LayerNorm(embed_dim)
        self.proj=nn.Linear(embed_dim, proj_dim,bias=False)

    def build_causal_mask(self, seq_len):
        mask = torch.empty(seq_len, seq_len).fill_(float('-inf'))
        mask.triu_(1) 
        return mask

    def forward(self, x):
        batch_size, seq_len = x.size()
        
        key_padding_mask = (x == self.padding_idx)
        
        causal_mask = self.build_causal_mask(seq_len).to(x.device)

        token_embeds = self.token_embedding(x)
        x = token_embeds + self.positional_embedding[:, :seq_len, :]

        for layer in self.layers:
            x = layer(x, attn_mask=causal_mask, key_padding_mask=key_padding_mask)

        x = self.ln_final(x)

        eos_indices = (x.shape[1] - key_padding_mask.int().sum(dim=1)) - 1
        eos_indices = torch.clamp(eos_indices, min=0)
        
        eos_features = x[torch.arange(batch_size), eos_indices]
        
        projected_features = self.proj(eos_features)
        
        return projected_features 


class ImageEncoder(nn.Module):
    def __init__(self, input_channels=3, embed_dim=384, num_heads=6, num_layers=12, ffn_dim=1536, num_patches=196, proj_dim=512, dropout=0.1, patch_size=16):
        super().__init__()
        
        self.patch_embed = nn.Conv2d(input_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        self.class_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        
        self.positional_embedding = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)

        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout, ffn_dim) for _ in range(num_layers)
        ])
        
        self.ln_final = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, proj_dim, bias=False)

    def forward(self, x,return_features=False):
        batch_size = x.size(0)
        
        x = self.patch_embed(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)

        class_token = self.class_token.expand(batch_size, -1, -1)
        x = torch.cat((class_token, x), dim=1)
        
        x = x + self.positional_embedding
        
        for layer in self.layers:
            x = layer(x)
            
        x = self.ln_final(x)
        if return_features:
            return x
        
        class_token_features = x[:, 0, :]
        projected_features = self.proj(class_token_features)
        
        return projected_features
    
    
