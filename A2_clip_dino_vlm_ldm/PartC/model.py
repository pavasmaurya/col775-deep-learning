import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels=None, time_emb_dim=None, num_groups=32):
        super().__init__()
        
        self.out_channels = out_channels or in_channels
        
        groups1 = min(num_groups, in_channels)
        groups2 = min(num_groups, self.out_channels)

        self.gn1 = nn.GroupNorm(num_groups=groups1, num_channels=in_channels)
        self.activation = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, self.out_channels, kernel_size=3, padding=1)
        
        if time_emb_dim is not None:
            self.time_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, self.out_channels)
            )
        else:
            self.time_proj = None

        self.gn2 = nn.GroupNorm(num_groups=groups2, num_channels=self.out_channels)
        self.conv2 = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, padding=1)

        if in_channels != self.out_channels:
            self.skip_connection = nn.Conv2d(in_channels, self.out_channels, kernel_size=1)
        else:
            self.skip_connection = nn.Identity()

    def forward(self, x, time_emb=None):
        out = self.gn1(x)
        out = self.activation(out)
        out = self.conv1(out)
        
        if time_emb is not None and self.time_proj is not None:
            t = self.time_proj(time_emb) 
            
            t = t.unsqueeze(-1).unsqueeze(-1)
            out = out + t
            
        out = self.gn2(out)
        out = self.activation(out)
        out = self.conv2(out)
        
        return self.skip_connection(x) + out
    

class VAE_EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=32):
        super().__init__()
        self.resblock1 = ResBlock(in_channels=in_channels, out_channels=out_channels, num_groups=num_groups)
        
        self.resblock2 = ResBlock(in_channels=out_channels, out_channels=out_channels, num_groups=num_groups)
        
        self.downsample = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        out = self.resblock1(x)
        out = self.resblock2(out)
        out = self.downsample(out)
        return out
    
class VAE_Encoder(nn.Module):
    def __init__(self, in_channels=3, num_groups=32):
        super().__init__()
        
        self.init_conv = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        
        self.stage1 = VAE_EncoderBlock(32, 32, num_groups)
        
        self.stage2 = VAE_EncoderBlock(32, 64, num_groups)
        
        self.stage3 = VAE_EncoderBlock(64, 128, num_groups)

        self.mid_res1 = ResBlock(in_channels=128, out_channels=128, num_groups=num_groups)
        self.mid_res2 = ResBlock(in_channels=128, out_channels=128, num_groups=num_groups)
        
        self.bottleneck_conv = nn.Conv2d(128, 8, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        out = self.init_conv(x)
        
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        
        out = self.mid_res1(out)
        out = self.mid_res2(out)
        out = self.bottleneck_conv(out)
        
        return out
    
class VAE_DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, num_groups=32, scale_factor=2):
        super().__init__()
        
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=scale_factor, mode='nearest'),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        )
        
        self.resblock1 = ResBlock(in_channels=in_channels, out_channels=out_channels, num_groups=num_groups)
        
        self.resblock2 = ResBlock(in_channels=out_channels, out_channels=out_channels, num_groups=num_groups)

    def forward(self, x):
        out = self.upsample(x)
        out = self.resblock1(out)
        out = self.resblock2(out)
        return out
    
class VAE_Decoder(nn.Module):
    def __init__(self, in_channels=4, num_groups=32):
        super().__init__()
        
        self.init_conv = nn.Conv2d(in_channels, 128, kernel_size=3, stride=1, padding=1)

        self.mid_res1 = ResBlock(in_channels=128, out_channels=128, num_groups=num_groups)
        self.mid_res2 = ResBlock(in_channels=128, out_channels=128, num_groups=num_groups)
        
        self.stage1 = VAE_DecoderBlock(128, 128, num_groups)
        
        self.stage2 = VAE_DecoderBlock(128, 64, num_groups)
        
        self.stage3 = VAE_DecoderBlock(64, 32, num_groups)
        
        self.final_proj = nn.Sequential(
            nn.GroupNorm(num_groups=num_groups, num_channels=32),
            nn.SiLU(),
            nn.Conv2d(in_channels=32, out_channels=3, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        out = self.init_conv(x)

        out = self.mid_res1(out)
        out = self.mid_res2(out)
        
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        
        out = self.final_proj(out)
        
        return out
    
class SpatialTransformer(nn.Module):
    def __init__(self, image_embed_dim=256, text_embed_dim=512, num_heads=8):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(image_embed_dim)
        self.attn_self = nn.MultiheadAttention(
            embed_dim=image_embed_dim, 
            num_heads=num_heads, 
            batch_first=True
        )
        
        self.ln2 = nn.LayerNorm(image_embed_dim)
        self.attn_cross = nn.MultiheadAttention(
            embed_dim=image_embed_dim, 
            kdim=text_embed_dim, 
            vdim=text_embed_dim, 
            num_heads=num_heads, 
            batch_first=True
        )
        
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
        
        x_seq = x.view(B, C, -1).transpose(1, 2)
        
        norm1 = self.ln1(x_seq)
        attn1, _ = self.attn_self(query=norm1, key=norm1, value=norm1)
        x_seq = x_seq + attn1
        
        norm2 = self.ln2(x_seq)
        attn2, _ = self.attn_cross(query=norm2, key=context, value=context)
        x_seq = x_seq + attn2
        
        norm3 = self.ln3(x_seq)
        ffn_out = self.ffn(norm3)
        x_seq = x_seq + ffn_out
        
        out = x_seq.transpose(1, 2).view(B, C, H, W)
        
        return out
    
class DownStage(nn.Module):
    def __init__(self, in_channels=4, text_embed_dim=512, time_embed_dim=256, num_groups=32):
        super().__init__()
        
        self.d0_conv = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.d0_res1 = ResBlock(64, 64, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d0_res2 = ResBlock(64, 64, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d0_down = nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=2)

        self.d1_res1 = ResBlock(64, 128, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d1_res2 = ResBlock(128, 128, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d1_attn = SpatialTransformer(image_embed_dim=128, text_embed_dim=text_embed_dim)
        self.d1_down = nn.Conv2d(128, 128, kernel_size=3, padding=1, stride=2)

        self.d2_res1 = ResBlock(128, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d2_res2 = ResBlock(256, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.d2_attn = SpatialTransformer(image_embed_dim=256, text_embed_dim=text_embed_dim)

    def forward(self, x, t, c):
        x = self.d0_conv(x)
        x = self.d0_res1(x, t)
        x = self.d0_res2(x, t)
        skip0 = x
        x = self.d0_down(x)

        x = self.d1_res1(x, t)
        x = self.d1_res2(x, t)
        x = self.d1_attn(x, c)
        skip1 = x
        x = self.d1_down(x)

        x = self.d2_res1(x, t)
        x = self.d2_res2(x, t)
        x = self.d2_attn(x, c)
        skip2 = x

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
        return x
    
class UpStage(nn.Module):
    def __init__(self, out_channels=4, text_embed_dim=512, time_embed_dim=256, num_groups=32):
        super().__init__()
        
        self.u0_res1 = ResBlock(512, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u0_res2 = ResBlock(256, 256, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u0_attn = SpatialTransformer(image_embed_dim=256, text_embed_dim=text_embed_dim)
        self.u0_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 256, kernel_size=3, padding=1)
        )

        self.u1_res1 = ResBlock(384, 128, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u1_res2 = ResBlock(128, 128, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u1_attn = SpatialTransformer(image_embed_dim=128, text_embed_dim=text_embed_dim)
        self.u1_up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 128, kernel_size=3, padding=1)
        )

        self.u2_res1 = ResBlock(192, 64, time_emb_dim=time_embed_dim, num_groups=num_groups)
        self.u2_res2 = ResBlock(64, 64, time_emb_dim=time_embed_dim, num_groups=num_groups)
        
        self.u2_out = nn.Conv2d(64, out_channels, kernel_size=3, padding=1)

    def forward(self, x, skip0, skip1, skip2, t, c):
        x = torch.cat([x, skip2], dim=1)
        x = self.u0_res1(x, t)
        x = self.u0_res2(x, t)
        x = self.u0_attn(x, c)
        x = self.u0_up(x)

        x = torch.cat([x, skip1], dim=1)
        x = self.u1_res1(x, t)
        x = self.u1_res2(x, t)
        x = self.u1_attn(x, c)
        x = self.u1_up(x)

        x = torch.cat([x, skip0], dim=1)
        x = self.u2_res1(x, t)
        x = self.u2_res2(x, t)
        out = self.u2_out(x)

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
        
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim)
        )
        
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
            out_channels=in_channels,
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
        t = self.time_mlp(timestep) 
        
        x, skip0, skip1, skip2 = self.down_stage(x, t, context)
        
        x = self.mid_stage(x, t, context)
        
        noise_prediction = self.up_stage(x, skip0, skip1, skip2, t, context)
        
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
        std = torch.exp(0.5 * logvar)
        
        eps = torch.randn_like(std)
        
        return mu + eps * std

    def forward(self, x):
        encoded = self.encoder(x)
        
        mu, logvar = torch.chunk(encoded, chunks=2, dim=1)
        
        z = self.reparameterize(mu, logvar)
        
        x_recon = self.decoder(z)
        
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
        betas = self._cosine_beta_schedule(timesteps)
        
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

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
        
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        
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
        drop_mask = torch.rand(batch_size, device=device) < drop_prob
        
        if drop_mask.any():
            context = torch.where(
                drop_mask.view(-1, 1, 1),
                self.null_embedding, 
                context
            )
        t = torch.randint(0, self.timesteps, (batch_size,), device=device).long()

        noise = torch.randn_like(z_0)

        z_t = self.q_sample(x_start=z_0, t=t, noise=noise)

        predicted_noise = self.unet(z_t, t, context)

        loss = F.mse_loss(predicted_noise, noise)

        return loss