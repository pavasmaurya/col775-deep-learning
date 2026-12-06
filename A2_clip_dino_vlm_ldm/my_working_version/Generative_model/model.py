import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, time_emb_dim=None, num_groups=32):
        super().__init__()
        
        self.out_channels = out_channels or in_channels
        
        # GroupNorm safety check
        groups1 = min(num_groups, in_channels)
        groups2 = min(num_groups, self.out_channels)

        # 1. First Block
        self.gn1 = nn.GroupNorm(num_groups=groups1, num_channels=in_channels)
        self.activation = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, self.out_channels, kernel_size=3, padding=1)
        
        # 2. Time Embedding Projection (LDM Only)
        # If a time dimension is provided, create a linear projection layer.
        # It takes the (Batch, Time_Dim) vector and maps it to (Batch, Out_Channels)
        if time_emb_dim is not None:
            self.time_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, self.out_channels)
            )
        else:
            self.time_proj = None

        # 3. Second Block
        self.gn2 = nn.GroupNorm(num_groups=groups2, num_channels=self.out_channels)
        self.conv2 = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, padding=1)

        # 4. Skip Connection
        if in_channels != self.out_channels:
            self.skip_connection = nn.Conv2d(in_channels, self.out_channels, kernel_size=1)
        else:
            self.skip_connection = nn.Identity()

    def forward(self, x, time_emb=None):
        # --- First Half ---
        out = self.gn1(x)
        out = self.activation(out)
        out = self.conv1(out)
        
        # --- Time Injection (LDM Only) ---
        if time_emb is not None and self.time_proj is not None:
            # Pass time vector through the projection layer
            t = self.time_proj(time_emb) 
            
            # Reshape from (Batch, Channels) to (Batch, Channels, 1, 1) 
            # so PyTorch can broadcast (add) it across the spatial Height and Width of the image!
            t = t.unsqueeze(-1).unsqueeze(-1)
            out = out + t
            
        # --- Second Half ---
        out = self.gn2(out)
        out = self.activation(out)
        out = self.conv2(out)
        
        # --- Residual Addition ---
        return self.skip_connection(x) + out
    

class VAE_EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=32):
        super().__init__()
        # 1. The first ResBlock handles the channel transition (e.g., 32 -> 64)
        self.resblock1 = ResBlock(in_channels=in_channels, out_channels=out_channels, num_groups=num_groups)
        
        # 2. The second ResBlock keeps the new channel depth
        self.resblock2 = ResBlock(in_channels=out_channels, out_channels=out_channels, num_groups=num_groups)
        
        # 3. Downsample ONLY shrinks the spatial dimensions (stride=2), channels stay the same
        self.downsample = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        out = self.resblock1(x)
        out = self.resblock2(out)
        out = self.downsample(out)
        return out
    
class VAE_Encoder(nn.Module):
    def __init__(self, in_channels=3, num_groups=32):
        super().__init__()
        
        # --- 1. Initial Convolution ---
        # spatial: 128x128 -> 128x128 (stride=1 to prevent over-shrinking!)
        self.init_conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        
        # --- 2. Downsampling Stages ---
        # Stage 1: Channels 32 -> 32 | Spatial: 128 -> 64
        self.stage1 = VAE_EncoderBlock(32, 32, num_groups)
        
        # Stage 2: Channels 32 -> 64 | Spatial: 64 -> 32
        self.stage2 = VAE_EncoderBlock(32, 64, num_groups)
        
        # Stage 3: Channels 64 -> 128 | Spatial: 32 -> 16
        self.stage3 = VAE_EncoderBlock(64, 128, num_groups)

        # --- 3. Bottleneck (Mid) ---
        # 2 ResBlocks that maintain 128 channels and 16x16 spatial dims
        self.mid_res1 = ResBlock(in_channels=128, out_channels=128, num_groups=num_groups)
        self.mid_res2 = ResBlock(in_channels=128, out_channels=128, num_groups=num_groups)
        
        # Final projection to 8 channels (4 for mean, 4 for logvar)
        self.bottleneck_conv = nn.Conv2d(128, 8, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        # 1. Init
        out = self.init_conv(x)
        
        # 2. Downsample
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        
        # 3. Bottleneck
        out = self.mid_res1(out)
        out = self.mid_res2(out)
        out = self.bottleneck_conv(out)
        
        # Output shape: (Batch, 8, 16, 16)
        return out
    
class VAE_DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=32, scale_factor=2):
        super().__init__()
        
        # 1. Upsampling (Spatial expansion: e.g., 16x16 -> 32x32)
        # FIX: Uses in_channels, and added padding=1 to prevent spatial cropping
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='nearest'),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        )
        
        # 2. First ResBlock (Handles channel transition: e.g., 128 -> 64)
        self.resblock1 = ResBlock(in_channels=in_channels, out_channels=out_channels, num_groups=num_groups)
        
        # 3. Second ResBlock (Maintains new channel depth)
        self.resblock2 = ResBlock(in_channels=out_channels, out_channels=out_channels, num_groups=num_groups)

    def forward(self, x):
        out = self.upsample(x)
        out = self.resblock1(out)
        out = self.resblock2(out)
        return out
    
class VAE_Decoder(nn.Module):
    def __init__(self, in_channels=4, num_groups=32):
        super().__init__()
        
        # --- 1. Initial Convolution ---
        # Expands the 4-channel latent back to 128 channels
        self.init_conv = nn.Conv2d(in_channels, 128, kernel_size=3, stride=1, padding=1)

        # --- 2. Bottleneck (Mid) ---
        # 2 ResBlocks that maintain 128 channels and 16x16 spatial dims
        self.mid_res1 = ResBlock(in_channels=128, out_channels=128, num_groups=num_groups)
        self.mid_res2 = ResBlock(in_channels=128, out_channels=128, num_groups=num_groups)
        
        # --- 3. Upsampling Stages ---
        # Stage 1: Channels 128 -> 128 | Spatial: 16 -> 32
        self.stage1 = VAE_DecoderBlock(128, 128, num_groups)
        
        # Stage 2: Channels 128 -> 64 | Spatial: 32 -> 64
        self.stage2 = VAE_DecoderBlock(128, 64, num_groups)
        
        # Stage 3: Channels 64 -> 32 | Spatial: 64 -> 128
        self.stage3 = VAE_DecoderBlock(64, 32, num_groups)
        
        # --- 4. Final Projection ---
        # Output projection to original RGB image channels (3)
        self.final_proj = nn.Sequential(
            nn.GroupNorm(num_groups=num_groups, num_channels=32),
            nn.SiLU(),
            nn.Conv2d(in_channels=32, out_channels=3, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        # 1. Init
        out = self.init_conv(x)

        # 2. Bottleneck
        out = self.mid_res1(out)
        out = self.mid_res2(out)
        
        # 3. Upsample Stages
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        
        # 4. Final Projection
        out = self.final_proj(out)
        
        # Output shape: (Batch, 3, 128, 128)
        return out
    
class SpatialTransformer(nn.Module):
    def __init__(self, image_embed_dim=256, text_embed_dim=512, num_heads=8):
        super().__init__()
        
        # 1. Self-Attention Block
        self.ln1 = nn.LayerNorm(image_embed_dim)
        self.attn_self = nn.MultiheadAttention(
            embed_dim=image_embed_dim, 
            num_heads=num_heads, 
            batch_first=True
        )
        
        # 2. Cross-Attention Block
        self.ln2 = nn.LayerNorm(image_embed_dim)
        self.attn_cross = nn.MultiheadAttention(
            embed_dim=image_embed_dim, 
            kdim=text_embed_dim, 
            vdim=text_embed_dim, 
            num_heads=num_heads, 
            batch_first=True
        )
        
        # 3. Feed Forward Network (Standard Transformer Expansion)
        self.ln3 = nn.LayerNorm(image_embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(image_embed_dim, image_embed_dim * 4),
            nn.SiLU(), 
            nn.Linear(image_embed_dim * 4, image_embed_dim)
        )

    def forward(self, x, context):
        """
        x: Image feature map from CNN. Shape: (Batch, Channels, Height, Width)
        context: Text embeddings from CLIP. Shape: (Batch, Seq_Len, Text_Dim) -> e.g., (B, 77, 512)
        """
        B, C, H, W = x.shape
        
        # =======================================================
        # PRE-PROCESSING: CNN Grid to Transformer Sequence
        # Flatten H and W: (B, C, H*W)
        # Transpose to match batch_first: (B, H*W, C)
        # =======================================================
        x_seq = x.view(B, C, -1).transpose(1, 2)
        
        # --- 1. Self-Attention (Looking at other pixels) ---
        norm1 = self.ln1(x_seq)
        # Q, K, and V are all the image sequence
        attn1, _ = self.attn_self(query=norm1, key=norm1, value=norm1)
        x_seq = x_seq + attn1  # Residual Add
        
        # --- 2. Cross-Attention (Looking at the text) ---
        norm2 = self.ln2(x_seq)
        # Q is the image. K and V are the text context!
        attn2, _ = self.attn_cross(query=norm2, key=context, value=context)
        x_seq = x_seq + attn2  # Residual Add
        
        # --- 3. Feed Forward ---
        norm3 = self.ln3(x_seq)
        ffn_out = self.ffn(norm3)
        x_seq = x_seq + ffn_out  # Residual Add
        
        # =======================================================
        # POST-PROCESSING: Transformer Sequence back to CNN Grid
        # Transpose back: (B, C, H*W)
        # Reshape to spatial grid: (B, C, H, W)
        # =======================================================
        out = x_seq.transpose(1, 2).view(B, C, H, W)
        
        return out
    
class DownStage(nn.Module):
    def __init__(self, in_channels=4, text_embed_dim=512, time_embed_dim=256, num_groups=32):
        super().__init__()
        
        # --- DownStage 0 ---
        # Channels: 4 -> 64. Spatial: 16x16 -> 8x8
        self.d0_conv = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.d0_res1 = ResBlock(64, 64, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d0_res2 = ResBlock(64, 64, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d0_down = nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=2)

        # --- DownStage 1 ---
        # Channels: 64 -> 128. Spatial: 8x8 -> 4x4
        self.d1_res1 = ResBlock(64, 128, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d1_res2 = ResBlock(128, 128, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d1_attn = SpatialTransformer(image_embed_dim=128, text_embed_dim=text_embed_dim)
        self.d1_down = nn.Conv2d(128, 128, kernel_size=3, padding=1, stride=2)

        # --- DownStage 2 ---
        # Channels: 128 -> 256. Spatial: 4x4 (No downsampling here!)
        self.d2_res1 = ResBlock(128, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d2_res2 = ResBlock(256, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d2_attn = SpatialTransformer(image_embed_dim=256, text_embed_dim=text_embed_dim)

    def forward(self, x, t, c):
        # Stage 0
        x = self.d0_conv(x)
        x = self.d0_res1(x, t)
        x = self.d0_res2(x, t)
        skip0 = x  # Save skip connection BEFORE downsampling (B, 64, 16, 16)
        x = self.d0_down(x)

        # Stage 1
        x = self.d1_res1(x, t)
        x = self.d1_res2(x, t)
        x = self.d1_attn(x, c)
        skip1 = x  # Save skip connection BEFORE downsampling (B, 128, 8, 8)
        x = self.d1_down(x)

        # Stage 2
        x = self.d2_res1(x, t)
        x = self.d2_res2(x, t)
        x = self.d2_attn(x, c)
        skip2 = x  # (B, 256, 4, 4)

        return x, skip0, skip1, skip2

class MidStage(nn.Module):
    def __init__(self, text_embed_dim=512, time_embed_dim=256, num_groups=32):
        super().__init__()
        self.res1 = ResBlock(256, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.attn = SpatialTransformer(image_embed_dim=256, text_embed_dim=text_embed_dim)
        self.res2 = ResBlock(256, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)

    def forward(self, x, t, c):
        x = self.res1(x, t)
        x = self.attn(x, c)
        x = self.res2(x, t)
        return x  # Out: (B, 256, 4, 4)
    
class UpStage(nn.Module):
    def __init__(self, out_channels=4, text_embed_dim=512, time_embed_dim=256, num_groups=32):
        super().__init__()
        
        # --- UpStage 0 ---
        # Input Channels: 256 (from MidStage) + 256 (skip2) = 512
        self.u0_res1 = ResBlock(512, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u0_res2 = ResBlock(256, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u0_attn = SpatialTransformer(image_embed_dim=256, text_embed_dim=text_embed_dim)
        self.u0_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 256, kernel_size=3, padding=1)
        )

        # --- UpStage 1 ---
        # Input Channels: 256 (from UpStage 0) + 128 (skip1) = 384
        self.u1_res1 = ResBlock(384, 128, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u1_res2 = ResBlock(128, 128, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u1_attn = SpatialTransformer(image_embed_dim=128, text_embed_dim=text_embed_dim)
        self.u1_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 128, kernel_size=3, padding=1)
        )

        # --- UpStage 2 ---
        # Input Channels: 128 (from UpStage 1) + 64 (skip0) = 192
        self.u2_res1 = ResBlock(192, 64, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u2_res2 = ResBlock(64, 64, time_emb_dim=time_embed_dim, num_groups=num_groups)
        
        # Final output prediction. Projects back down to 4 channels (the noise prediction)
        self.u2_out = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)

    def forward(self, x, skip0, skip1, skip2, t, c):
        # Stage 0
        x = torch.cat([x, skip2], dim=1) # dim=1 is the channel dimension
        x = self.u0_res1(x, t)
        x = self.u0_res2(x, t)
        x = self.u0_attn(x, c)
        x = self.u0_up(x) # Out: (B, 256, 8, 8)

        # Stage 1
        x = torch.cat([x, skip1], dim=1)
        x = self.u1_res1(x, t)
        x = self.u1_res2(x, t)
        x = self.u1_attn(x, c)
        x = self.u1_up(x) # Out: (B, 128, 16, 16)

        # Stage 2
        x = torch.cat([x, skip0], dim=1)
        x = self.u2_res1(x, t)
        x = self.u2_res2(x, t)
        out = self.u2_out(x) # Out: (B, 4, 16, 16)

        return out

class SinusoidalPositionEmbeddings(nn.Module):
    """
    Converts a raw integer timestep (e.g., t=342) into a high-dimensional 
    vector using sine and cosine frequencies.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ConditionalUNet(nn.Module):
    def __init__(self, in_channels=4, text_embed_dim=512, time_embed_dim=256, num_groups=32):
        super().__init__()
        
        # --- 1. Time Embedding MLP ---
        # Takes the raw sinusoidal wave and learns a richer representation
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
        # --- 2. The Three U-Net Stages ---
        self.down_stage = DownStage(
            in_channels=in_channels, 
            text_embed_dim=text_embed_dim, 
            time_embed_dim=time_embed_dim, 
            num_groups=num_groups
        )
        
        self.mid_stage = MidStage(
            text_embed_dim=text_embed_dim, 
            time_embed_dim=time_embed_dim, 
            num_groups=num_groups
        )
        
        self.up_stage = UpStage(
            out_channels=in_channels, # We are predicting the noise, which is the exact same shape as the input (4 channels)
            text_embed_dim=text_embed_dim, 
            time_embed_dim=time_embed_dim, 
            num_groups=num_groups
        )

    def forward(self, x, timestep, context):
        """
        x: Noisy Latent from VAE. Shape: (B, 4, 16, 16)
        timestep: 1D Tensor of integers. Shape: (B,)
        context: CLIP Text Embeddings. Shape: (B, Seq_Len, 512)
        """
        # 1. Generate the time vector 't' for this batch
        t = self.time_mlp(timestep) 
        
        # 2. DownStage (Extracts the skip connections!)
        x, skip0, skip1, skip2 = self.down_stage(x, t, context)
        
        # 3. MidStage (The Bottom of the U)
        x = self.mid_stage(x, t, context)
        
        # 4. UpStage (Injects the skip connections back in!)
        noise_prediction = self.up_stage(x, skip0, skip1, skip2, t, context)
        
        # Output shape: (B, 4, 16, 16) - The exact noise that needs to be subtracted!
        return noise_prediction
    
class VAE(nn.Module):
    def __init__(self, in_channels=3, latent_channels=4, num_groups=32):
        super().__init__()
        self.encoder = VAE_Encoder(in_channels=in_channels, num_groups=num_groups)
        self.decoder = VAE_Decoder(in_channels=latent_channels, num_groups=num_groups)

    def reparameterize(self, mu, logvar):
        """
        The Reparameterization Trick: z = mu + std * epsilon
        Allows backpropagation through the stochastic sampling process.
        """
        # std = exp(0.5 * logvar)
        std = torch.exp(0.5 * logvar)
        
        # Sample random noise from standard normal distribution
        eps = torch.randn_like(std)
        
        return mu + eps * std

    def forward(self, x):
        # 1. Encode the image into 8 channels
        encoded = self.encoder(x)
        
        # 2. Split the 8 channels into 4 for mean (mu) and 4 for log-variance (logvar)
        mu, logvar = torch.chunk(encoded, chunks=2, dim=1)
        
        # 3. Sample the latent vector z
        z = self.reparameterize(mu, logvar)
        
        # 4. Decode back to image space
        x_recon = self.decoder(z)
        
        # We return mu and logvar because we need them to calculate the KL-Divergence loss!
        return x_recon, mu, logvar
        
    def decode(self, z):
        """A helper method strictly for inference (LDM to Image)"""
        return self.decoder(z)
    
class LatentDiffusion(nn.Module):
    def __init__(self, unet, timesteps=500,text_embed_dim=512,max_seq_len=77):
        super().__init__()
        self.unet = unet
        self.timesteps = timesteps
        self.null_embedding = nn.Parameter(torch.randn(1, max_seq_len, text_embed_dim))
        # Generate the cosine schedule
        betas = self._cosine_beta_schedule(timesteps)
        
        # Calculate alphas
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Register buffers so these tensors automatically move to the GPU with the model!
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))

    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """
        Generates the cosine noise schedule.
        's' is an offset to prevent the noise from being too small at t=0.
        """
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        
        # Calculate f(t)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        
        # Derive betas: beta_t = 1 - (alpha_cumprod_t / alpha_cumprod_{t-1})
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        
        # Clip betas to prevent numerical singularities near t=T
        return torch.clip(betas, 0.0001, 0.9999)

    def extract(self, a, t, x_shape):
        """
        Utility function to extract the correct time step parameter from the schedule,
        and reshape it to match the image dimensions for broadcasting.
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start, t, noise):
        """
        The Forward Process: Add noise to the clean latent based on the timestep 't'.
        Formula: z_t = sqrt(alpha_cumprod) * z_0 + sqrt(1 - alpha_cumprod) * noise
        """
        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def forward(self, z_0, context,drop_prob=0.1):
        """
        The Training Step.
        z_0: The CLEAN, NORMALIZED latents from the VAE. Shape: (B, 4, 16, 16)
        context: The CLIP text embeddings. Shape: (B, Seq_Len, 512)
        """
        batch_size = z_0.shape[0]
        device = z_0.device
        # --- CFG: 10% Prompt Dropout ---
        # Create a boolean mask: True with 10% probability
        drop_mask = torch.rand(batch_size, device=device) < drop_prob
        
        # Replace the context with the null embedding where the mask is True
        # context shape: (B, 77, 512). null_embedding expands to match the batch.
        if drop_mask.any():
            context = torch.where(
                drop_mask.view(-1, 1, 1), # Reshape for broadcasting
                self.null_embedding, 
                context
            )
        # 1. Randomly sample a timestep 't' for every image in the batch
        # timesteps are integers from [0, T-1]
        t = torch.randint(0, self.timesteps, (batch_size,), device=device).long()

        # 2. Generate the pure Gaussian noise we want to add
        noise = torch.randn_like(z_0)

        # 3. Add the noise to the latents (The Forward Process)
        z_t = self.q_sample(x_start=z_0, t=t, noise=noise)

        # 4. Ask the U-Net to predict the noise
        # Note: If you are doing Classifier-Free Guidance (CFG), your train.py 
        # should occasionally pass a zeroed-out 'context' tensor here!
        predicted_noise = self.unet(z_t, t, context)

        # 5. Calculate the MSE Loss
        loss = F.mse_loss(predicted_noise, noise)

        return loss