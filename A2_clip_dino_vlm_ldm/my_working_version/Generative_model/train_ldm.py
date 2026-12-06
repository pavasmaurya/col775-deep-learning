import os
import json
import torch
from torch.optim import AdamW
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import CLIPTextModel

from dataset import create_diffusion_dataloaders
from model import VAE, ConditionalUNet, LatentDiffusion

class DiffusionTrainer:
    def __init__(self, args):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.args = args
        
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        self.checkpoint_path = os.path.join(self.args.checkpoint_dir, 'ldm_latest.pth')
        self.best_path = os.path.join(self.args.checkpoint_dir, 'ldm_best.pth')
        self.metrics_path = os.path.join(self.args.checkpoint_dir, 'ldm_metrics.json')

        # 1. Initialize Dataloaders
        print("Initializing dataloaders...")
        self.train_loader, self.val_loader, _ = create_diffusion_dataloaders(
            args.train_img_dir, args.train_json, args.val_img_dir, args.val_json, args.batch_size
        )
        
        # 2. Load Pre-computed Latent Statistics
        print("Loading latent statistics...")
        stats = torch.load(args.latent_stats_path, map_location=self.device)
        self.latent_mean = stats['mean']
        self.latent_std = stats['std']

        # 3. Load FROZEN Encoders (VAE and CLIP)
        print("Loading frozen VAE and CLIP Text Encoder...")
        self.vae = VAE(in_channels=3, latent_channels=4).to(self.device)
        self.vae.load_state_dict(torch.load(args.vae_weights_path, map_location=self.device)['model_state_dict'])
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False
            
        self.text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.text_encoder.eval()
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        # 4. Initialize LDM (U-Net + Noise Scheduler)
        print("Initializing Latent Diffusion Model...")
        unet = ConditionalUNet(in_channels=4, text_embed_dim=512)
        self.ldm = LatentDiffusion(unet, timesteps=500).to(self.device)
        self.optimizer = AdamW(self.ldm.parameters(), lr=self.args.lr)
        
        # 5. Training State
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.metrics = {'train_loss': [], 'val_loss': []}

        # 6. Resume if requested
        if self.args.resume:
            self.load_checkpoint()

    def train_one_epoch(self):
        self.ldm.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}/{self.args.epochs} [Train]")
        for images, input_ids in pbar:
            images = images.to(self.device)
            input_ids = input_ids.to(self.device)
            
            # --- 1. Prepare Data (No Gradients Needed Here!) ---
            with torch.no_grad():
                # A. Get Context from CLIP. We want the full sequence (last_hidden_state), not the pooled output.
                # Shape: (Batch, 77, 512)
                context = self.text_encoder(input_ids).last_hidden_state
                
                # B. Get clean latents from VAE
                # We extract 'mu' (the deterministic center of the latent space)
                _, mu, _ = self.vae(images)
                
                # C. Normalize the latents! (CRITICAL STEP)
                z_0 = (mu - self.latent_mean) / self.latent_std
            
            # --- 2. Diffusion Forward Pass & Loss ---
            self.optimizer.zero_grad()
            
            # The LatentDiffusion class handles the time sampling, noise injection, 
            # 10% prompt dropout, and MSE loss calculation automatically!
            loss = self.ldm(z_0=z_0, context=context, drop_prob=0.1)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'Noise MSE': f"{loss.item():.4f}"})
            
        return total_loss / len(self.train_loader)

    def validate(self):
        self.ldm.eval()
        total_loss = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch+1}/{self.args.epochs} [Val]")
            for images, input_ids in pbar:
                images = images.to(self.device)
                input_ids = input_ids.to(self.device)
                
                context = self.text_encoder(input_ids).last_hidden_state
                _, mu, _ = self.vae(images)
                z_0 = (mu - self.latent_mean) / self.latent_std
                
                # Disable prompt dropout during validation to test strict prompt adherence
                loss = self.ldm(z_0=z_0, context=context, drop_prob=0.0)
                total_loss += loss.item()
                
        return total_loss / len(self.val_loader)

    def save_checkpoint(self, val_loss):
        state = {
            'epoch': self.current_epoch,
            'model_state_dict': self.ldm.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss
        }
        torch.save(state, self.checkpoint_path)
        
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save(state, self.best_path)
            print(f"--> Saved new best LDM (Val Loss: {val_loss:.4f})")
            
        with open(self.metrics_path, 'w') as f:
            json.dump(self.metrics, f)

    def load_checkpoint(self):
        if os.path.exists(self.checkpoint_path):
            print(f"Resuming from checkpoint: {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.ldm.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.current_epoch = checkpoint['epoch'] + 1
            self.best_val_loss = checkpoint['best_val_loss']
            
            if os.path.exists(self.metrics_path):
                with open(self.metrics_path, 'r') as f:
                    self.metrics = json.load(f)

    def plot_metrics(self):
        epochs = range(1, len(self.metrics['train_loss']) + 1)
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, self.metrics['train_loss'], label='Train Noise MSE')
        plt.plot(epochs, self.metrics['val_loss'], label='Val Noise MSE')
        plt.title('Diffusion Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.args.checkpoint_dir, 'ldm_loss_curves.png'))
        plt.close()

    def fit(self):
        print(f"\nStarting LDM training on {self.device}...")
        
        while self.current_epoch < self.args.epochs:
            train_loss = self.train_one_epoch()
            val_loss = self.validate()
            
            self.metrics['train_loss'].append(train_loss)
            self.metrics['val_loss'].append(val_loss)
            
            self.save_checkpoint(val_loss)
            self.plot_metrics()
            
            print(f"End of Epoch {self.current_epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}\n")
            self.current_epoch += 1

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    
    # Dataset & Stats args
    parser.add_argument('--train_img_dir', type=str, required=True)
    parser.add_argument('--train_json', type=str, required=True)
    parser.add_argument('--val_img_dir', type=str, required=True)
    parser.add_argument('--val_json', type=str, required=True)
    parser.add_argument('--vae_weights_path', type=str, required=True, help="Path to best VAE checkpoint")
    parser.add_argument('--latent_stats_path', type=str, default='latent_stats.pt')
    
    # Training args
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--resume', action='store_true', help="Resume from ldm_latest.pth")
    
    args = parser.parse_args()
    
    trainer = DiffusionTrainer(args)
    trainer.fit()