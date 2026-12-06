import os
import torch
import torchvision
from tqdm import tqdm
from cleanfid import fid
from transformers import CLIPTextModel, CLIPTokenizer

from dataset import create_diffusion_dataloaders
from model import VAE, ConditionalUNet, LatentDiffusion

class DiffusionEvaluator:
    def __init__(self, args):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.args = args
        
        # Output directories for FID calculation
        self.real_dir = os.path.join(args.output_dir, 'real_val_images')
        self.vae_recon_dir = os.path.join(args.output_dir, 'vae_reconstructions')
        self.ldm_gen_dir = os.path.join(args.output_dir, 'ldm_generations')
        
        os.makedirs(self.real_dir, exist_ok=True)
        os.makedirs(self.vae_recon_dir, exist_ok=True)
        os.makedirs(self.ldm_gen_dir, exist_ok=True)

        print("Loading Dataloader...")
        _, self.val_loader, self.tokenizer = create_diffusion_dataloaders(
            args.train_img_dir, args.train_json, args.val_img_dir, args.val_json, args.batch_size
        )
        
        print("Loading Latent Statistics...")
        stats = torch.load(args.latent_stats_path, map_location=self.device)
        self.latent_mean = stats['mean']
        self.latent_std = stats['std']

        print("Loading Models...")
        self.vae = VAE(in_channels=3, latent_channels=4).to(self.device)
        self.vae.load_state_dict(torch.load(args.vae_weights, map_location=self.device)['model_state_dict'])
        self.vae.eval()
        
        self.text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.text_encoder.eval()
        
        unet = ConditionalUNet(in_channels=4, text_embed_dim=512)
        self.ldm = LatentDiffusion(unet, timesteps=500).to(self.device)
        self.ldm.load_state_dict(torch.load(args.ldm_weights, map_location=self.device)['model_state_dict'])
        self.ldm.eval()

        # Extract DDPM scheduling variables directly from the LDM buffers
        self.timesteps = self.ldm.timesteps
        self.betas = self.ldm.betas
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = self.ldm.alphas_cumprod

    def save_image_batch(self, tensor, folder, start_idx):
        """Converts [-1, 1] tensors back to [0, 1] and saves them as PNGs."""
        tensor = (tensor + 1.0) / 2.0
        tensor = torch.clamp(tensor, 0.0, 1.0)
        for i, img in enumerate(tensor):
            path = os.path.join(folder, f"img_{start_idx + i:05d}.png")
            torchvision.utils.save_image(img, path)

    @torch.no_grad()
    def generate_images(self, text_context, guidance_scale=4.0):
        """
        The DDPM Sampling Loop with Classifier-Free Guidance.
        """
        batch_size = text_context.shape[0]
        
        # 1. Start with pure Gaussian noise: (B, 4, 16, 16)
        z_t = torch.randn((batch_size, 4, 16, 16), device=self.device)
        
        # Extract the learned null embedding from the LDM for unconditional generation
        null_context = self.ldm.null_embedding.repeat(batch_size, 1, 1)

        # 2. Iteratively denoise backwards from t=499 to t=0
        for i in tqdm(reversed(range(self.timesteps)), desc="DDPM Sampling", leave=False):
            t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
            
            # --- CFG Logic ---
            # To save time, we batch the conditional and unconditional passes together
            z_t_double = torch.cat([z_t, z_t], dim=0)
            t_double = torch.cat([t, t], dim=0)
            context_double = torch.cat([text_context, null_context], dim=0)
            
            # Predict noise
            noise_pred_double = self.ldm.unet(z_t_double, t_double, context_double)
            eps_cond, eps_uncond = torch.chunk(noise_pred_double, 2, dim=0)
            
            # Apply Assignment CFG Formula: (1 + s) * cond - s * uncond
            eps_cfg = (1.0 + guidance_scale) * eps_cond - guidance_scale * eps_uncond
            
            # --- DDPM Mathematical Update ---
            alpha_t = self.alphas[i]
            alpha_cumprod_t = self.alphas_cumprod[i]
            beta_t = self.betas[i]
            
            # Compute the clean image representation approximation
            z_t_minus_1 = (1.0 / torch.sqrt(alpha_t)) * (z_t - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_cumprod_t)) * eps_cfg)
            
            # Add Langevin noise for all steps except the very last one (t=0)
            if i > 0:
                langevin_noise = torch.randn_like(z_t)
                z_t_minus_1 = z_t_minus_1 + torch.sqrt(beta_t) * langevin_noise
                
            z_t = z_t_minus_1

        # 3. De-normalize the final latents
        z_0 = (z_t * self.latent_std) + self.latent_mean
        
        # 4. Decode into RGB space
        generated_images = self.vae.decode(z_0)
        return generated_images

    @torch.no_grad()
    def _save_qualitative_grids(self, n_rows=6):
        """Save paired (real | VAE recon) and (caption | LDM generation) grids."""
        import json as _json
        import matplotlib.pyplot as plt

        val_json_path = self.args.val_json
        with open(val_json_path, 'r') as f:
            val_ann = _json.load(f)

        # --- VAE grid: first N val images, side-by-side with reconstructions ---
        images, input_ids = next(iter(self.val_loader))
        images = images[:n_rows].to(self.device)
        input_ids = input_ids[:n_rows].to(self.device)

        recon, _, _ = self.vae(images)
        context = self.text_encoder(input_ids).last_hidden_state
        gen = self.generate_images(context, guidance_scale=self.args.guidance_scale)

        def to_plot(t):
            t = (t.cpu() + 1.0) / 2.0
            t = torch.clamp(t, 0.0, 1.0)
            return t.permute(0, 2, 3, 1).numpy()

        reals = to_plot(images)
        recons = to_plot(recon)
        gens = to_plot(gen)

        fig, axes = plt.subplots(n_rows, 2, figsize=(6, 3 * n_rows))
        for i in range(n_rows):
            axes[i, 0].imshow(reals[i]); axes[i, 0].axis('off'); axes[i, 0].set_title('Real', fontsize=8)
            axes[i, 1].imshow(recons[i]); axes[i, 1].axis('off'); axes[i, 1].set_title('VAE recon', fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(self.args.output_dir, 'vae_reconstruction_grid.png'), dpi=150, bbox_inches='tight')
        plt.close()

        # --- LDM grid: caption -> generated image ---
        fig, axes = plt.subplots(n_rows, 2, figsize=(8, 3 * n_rows))
        for i in range(n_rows):
            axes[i, 0].imshow(reals[i]); axes[i, 0].axis('off'); axes[i, 0].set_title('Ground truth', fontsize=8)
            axes[i, 1].imshow(gens[i]); axes[i, 1].axis('off')
            cap = val_ann[i].get('caption', '')
            axes[i, 1].set_title(f"LDM gen\n{cap[:90]}", fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(self.args.output_dir, 'ldm_generation_grid.png'), dpi=150, bbox_inches='tight')
        plt.close()

    @torch.no_grad()
    def evaluate(self):
        print("\n=== Starting Evaluation Pipeline ===")
        img_count = 0

        for images, input_ids in tqdm(self.val_loader, desc="Processing Validation Set"):
            images = images.to(self.device)
            input_ids = input_ids.to(self.device)
            batch_size = images.shape[0]

            # 1. Save Ground Truth Images (Needed for FID comparison)
            self.save_image_batch(images, self.real_dir, img_count)

            # 2. Generate VAE Reconstructions
            recon_images, _, _ = self.vae(images)
            self.save_image_batch(recon_images, self.vae_recon_dir, img_count)

            # 3. Generate LDM Images from Text
            context = self.text_encoder(input_ids).last_hidden_state
            gen_images = self.generate_images(context, guidance_scale=self.args.guidance_scale)
            self.save_image_batch(gen_images, self.ldm_gen_dir, img_count)

            img_count += batch_size

        # 4. Qualitative sample grids
        print("\nSaving qualitative sample grids...")
        self._save_qualitative_grids(n_rows=6)

        print("\n=== Computing Frechet Inception Distance (FID) ===")

        vae_fid = fid.compute_fid(self.real_dir, self.vae_recon_dir, device=self.device)
        print(f"VAE Reconstruction FID: {vae_fid:.4f}")

        ldm_fid = fid.compute_fid(self.real_dir, self.ldm_gen_dir, device=self.device)
        print(f"LDM Text-to-Image FID:  {ldm_fid:.4f}")

        with open(os.path.join(self.args.output_dir, 'fid_results.json'), 'w') as f:
            import json as _json
            _json.dump({'vae_recon_fid': vae_fid, 'ldm_gen_fid': ldm_fid,
                        'num_samples': img_count,
                        'guidance_scale': self.args.guidance_scale}, f, indent=2)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    
    # Dataset args
    parser.add_argument('--train_img_dir', type=str, required=True)
    parser.add_argument('--train_json', type=str, required=True)
    parser.add_argument('--val_img_dir', type=str, required=True)
    parser.add_argument('--val_json', type=str, required=True)
    
    # Checkpoint paths
    parser.add_argument('--vae_weights', type=str, default='checkpoints/vae_best.pth')
    parser.add_argument('--ldm_weights', type=str, default='checkpoints/ldm_best.pth')
    parser.add_argument('--latent_stats_path', type=str, default='latent_stats.pt')
    
    # Output and inference args
    parser.add_argument('--output_dir', type=str, default='evaluation_results')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--guidance_scale', type=float, default=4.0)
    
    args = parser.parse_args()
    
    evaluator = DiffusionEvaluator(args)
    evaluator.evaluate()