import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1, ffn_dim=2048):
        # super() without arguments is perfectly fine in Python 3+
        super().__init__() 
        
        # Added batch_first=True
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True 
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Added dropout inside the FFN
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Dropout for the residual connections
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    # Added mask parameters
    def forward(self, x, attn_mask=None, key_padding_mask=None):
        # 1. Self-Attention (Pre-Norm)
        norm1 = self.norm1(x)
        
        # Pass masks to the attention layer
        attn_output, attn_weights = self.attention(
            norm1, norm1, norm1, 
            attn_mask=attn_mask, 
            key_padding_mask=key_padding_mask,
            need_weights=False # Optimization: Set to False unless you specifically need to plot the attention maps. Saves memory during training.
        )
        
        # 2. Add & Norm (Residual 1 with Dropout)
        x = x + self.dropout1(attn_output)
        
        # 3. FFN (Pre-Norm)
        norm2 = self.norm2(x)
        ffn_output = self.ffn(norm2)
        
        # 4. Add & Norm (Residual 2 with Dropout)
        x = x + self.dropout2(ffn_output)
        
        # Typically, you only return 'x' unless you specifically need the weights later
        return x

class TextEncoder(nn.Module):
    # Setting defaults based on your assignment specs (384 hidden, 6 heads, 6 layers, 1536 ffn, 512 proj)
    def __init__(self, vocab_size, embed_dim=384, num_heads=6, num_layers=6, ffn_dim=1536, max_seq_len=77, proj_dim=512, padding_idx=0, dropout=0.1):
        super().__init__()
        self.padding_idx = padding_idx
        
        # 1. Embeddings
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.positional_embedding = nn.Parameter(torch.randn(1, max_seq_len, embed_dim) * 0.02)
        
        # 2. Transformer Stack
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout, ffn_dim) for _ in range(num_layers)
        ])
        # 3. Final Projection
        self.ln_final = nn.LayerNorm(embed_dim)
        self.proj=nn.Linear(embed_dim, proj_dim,bias=False)

    def build_causal_mask(self, seq_len):
        # Creates an upper-triangular matrix filled with -inf, with 0s on the diagonal and below.
        # This prevents tokens from attending to future tokens.
        mask = torch.empty(seq_len, seq_len).fill_(float('-inf'))
        mask.triu_(1) 
        return mask

    def forward(self, x):
        batch_size, seq_len = x.size()
        
        # --- A. Create Masks ---
        # 1. Padding mask: True where the token is padding
        key_padding_mask = (x == self.padding_idx)
        
        # 2. Causal mask: send to the same device as input
        causal_mask = self.build_causal_mask(seq_len).to(x.device)

        # --- B. Embeddings ---
        token_embeds = self.token_embedding(x)
        # Slice pos_embed to match actual sequence length of the batch
        x = token_embeds + self.positional_embedding[:, :seq_len, :]

        # --- C. Transformer Blocks ---
        # BUG FIX: You must iterate through a ModuleList
        for layer in self.layers:
            x = layer(x, attn_mask=causal_mask, key_padding_mask=key_padding_mask)

        # --- D. Final LayerNorm ---
        x = self.ln_final(x)

        # --- E. Extract EOS Token and Project ---
        # We need the representation of the final non-padding token.
        # We find how many tokens are NOT padding in each sequence, and subtract 1 for zero-indexing.
        eos_indices = (x.shape[1] - key_padding_mask.int().sum(dim=1)) - 1
        eos_indices = torch.clamp(eos_indices, min=0) # Safety catch
        
        # Extract the specific feature vector for the EOS token for every item in the batch
        # x is shape (batch, seq_len, embed_dim), we use advanced indexing to get (batch, embed_dim)
        eos_features = x[torch.arange(batch_size), eos_indices]
        
        # Project into the 512-dimensional joint embedding space
        projected_features = self.proj(eos_features)
        
        return projected_features 


class ImageEncoder(nn.Module):
    # Updated defaults to match assignment specs exactly
    def __init__(self, input_channels=3, embed_dim=384, num_heads=6, num_layers=12, ffn_dim=1536, num_patches=196, proj_dim=512, dropout=0.1, patch_size=16):
        super().__init__()
        
        # 1. Patch Embedding (Conv2d to create patches and project to embed_dim)
        self.patch_embed = nn.Conv2d(input_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        # 2. Class Token (Learnable)
        self.class_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        
        # 3. Positional Embedding (Learnable) - Size is num_patches + 1 for the CLS token
        self.positional_embedding = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)

        # 4. Transformer Stack
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout, ffn_dim) for _ in range(num_layers)
        ])
        
        # 5. Final Normalization and Projection
        self.ln_final = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, proj_dim, bias=False)

    def forward(self, x,return_features=False):
        batch_size = x.size(0)
        
        # --- A. Patch Embedding ---
        # Input x shape: (batch_size, 3, 224, 224)
        x = self.patch_embed(x)  # Shape: (batch_size, embed_dim, 14, 14)
        x = x.flatten(2)         # Shape: (batch_size, embed_dim, 196)
        x = x.transpose(1, 2)    # Shape: (batch_size, 196, embed_dim)    

        # --- B. Add Class Token ---
        class_token = self.class_token.expand(batch_size, -1, -1)
        x = torch.cat((class_token, x), dim=1)  # Shape: (batch_size, 197, embed_dim)
        
        # --- C. Add Positional Embedding ---
        x = x + self.positional_embedding
        
        # --- D. Transformer Blocks ---
        for layer in self.layers:
            x = layer(x)
            
        # --- E. Final LayerNorm ---
        x = self.ln_final(x)
        if return_features:
            return x
        
        # --- F. Extract Class Token and Project ---
        class_token_features = x[:, 0, :]
        projected_features = self.proj(class_token_features)
        
        return projected_features
    
    
