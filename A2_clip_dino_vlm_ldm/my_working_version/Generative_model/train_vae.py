import os
import json
import torch
import torch.nn.functional as F
from torch.optim import AdamW
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import create_diffusion_dataloaders
from model import VAE

class VAETrainer:
    def __init__(self, args):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.args = args
        
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        self.checkpoint_path = os.path.join(self.args.checkpoint_dir, 'vae_latest.pth')
        self.best_path = os.path.join(self.args.checkpoint_dir, 'vae_best.pth')
        self.metrics_path = os.path.join(self.args.checkpoint_dir, 'vae_metrics.json')

        # 1. Initialize Dataloaders
        print("Initializing dataloaders...")
        self.train_loader, self.val_loader, _ = create_diffusion_dataloaders(
            args.train_img_dir, args.train_json, args.val_img_dir, args.val_json, args.batch_size
        )
        
        # 2. Initialize Model & Optimizer
        self.model = VAE(in_channels=3, latent_channels=4).to(self.device)
        self.optimizer = AdamW(self.model.parameters(), lr=self.args.lr)
        
        # 3. Training State
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.metrics = {
            'train_loss': [], 'val_loss': [], 
            'train_mse': [], 'val_mse': [], 
            'train_kl': [], 'val_kl': []
        }

        # 4. Resume if requested
        if self.args.resume:
            self.load_checkpoint()

    def criterion(self, recon_x, x, mu, logvar):
        """Calculates MSE and Analytical KL-Divergence Loss."""
        mse_loss = F.mse_loss(recon_x, x, reduction='mean')
        
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=[1, 2, 3])
        kl_loss = torch.mean(kl_loss)
        
        total_loss = mse_loss + self.args.kl_weight * kl_loss
        return total_loss, mse_loss, kl_loss

    def train_one_epoch(self):
        self.model.train()
        total_loss, total_mse, total_kl = 0, 0, 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}/{self.args.epochs} [Train]")
        for images, _ in pbar:
            images = images.to(self.device)
            
            self.optimizer.zero_grad()
            recon_images, mu, logvar = self.model(images)
            
            loss, mse, kl = self.criterion(recon_images, images, mu, logvar)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            total_mse += mse.item()
            total_kl += kl.item()
            
            pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'MSE': f"{mse.item():.4f}"})
            
        num_batches = len(self.train_loader)
        return total_loss / num_batches, total_mse / num_batches, total_kl / num_batches

    def validate(self):
        self.model.eval()
        total_loss, total_mse, total_kl = 0, 0, 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch+1}/{self.args.epochs} [Val]")
            for images, _ in pbar:
                images = images.to(self.device)
                recon_images, mu, logvar = self.model(images)
                
                loss, mse, kl = self.criterion(recon_images, images, mu, logvar)
                
                total_loss += loss.item()
                total_mse += mse.item()
                total_kl += kl.item()
                
        num_batches = len(self.val_loader)
        return total_loss / num_batches, total_mse / num_batches, total_kl / num_batches

    def save_checkpoint(self, val_loss):
        state = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss
        }
        
        # Always save the latest state
        torch.save(state, self.checkpoint_path)
        
        # Save best model
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save(state, self.best_path)
            print(f"--> Saved new best model (Val Loss: {val_loss:.4f})")
            
        # Save metrics dictionary
        with open(self.metrics_path, 'w') as f:
            json.dump(self.metrics, f)

    def load_checkpoint(self):
        if os.path.exists(self.checkpoint_path):
            print(f"Resuming from checkpoint: {self.checkpoint_path}")
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.current_epoch = checkpoint['epoch'] + 1
            self.best_val_loss = checkpoint['best_val_loss']
            
            if os.path.exists(self.metrics_path):
                with open(self.metrics_path, 'r') as f:
                    self.metrics = json.load(f)
        else:
            print("No checkpoint found. Starting from scratch.")

    def plot_metrics(self):
        epochs = range(1, len(self.metrics['train_loss']) + 1)
        plt.figure(figsize=(15, 5))
        
        # Plot Total Loss
        plt.subplot(1, 3, 1)
        plt.plot(epochs, self.metrics['train_loss'], label='Train')
        plt.plot(epochs, self.metrics['val_loss'], label='Val')
        plt.title('Total Loss')
        plt.xlabel('Epoch')
        plt.legend()
        
        # Plot MSE Loss
        plt.subplot(1, 3, 2)
        plt.plot(epochs, self.metrics['train_mse'], label='Train MSE')
        plt.plot(epochs, self.metrics['val_mse'], label='Val MSE')
        plt.title('Reconstruction (MSE) Loss')
        plt.xlabel('Epoch')
        plt.legend()
        
        # Plot KL Loss
        plt.subplot(1, 3, 3)
        plt.plot(epochs, self.metrics['train_kl'], label='Train KL')
        plt.plot(epochs, self.metrics['val_kl'], label='Val KL')
        plt.title('KL Divergence Loss')
        plt.xlabel('Epoch')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.args.checkpoint_dir, 'vae_loss_curves.png'))
        plt.close()

    def fit(self):
        print(f"Starting training on device: {self.device}")
        
        while self.current_epoch < self.args.epochs:
            # 1. Train and Validate
            train_loss, train_mse, train_kl = self.train_one_epoch()
            val_loss, val_mse, val_kl = self.validate()
            
            # 2. Update Metrics
            self.metrics['train_loss'].append(train_loss)
            self.metrics['train_mse'].append(train_mse)
            self.metrics['train_kl'].append(train_kl)
            self.metrics['val_loss'].append(val_loss)
            self.metrics['val_mse'].append(val_mse)
            self.metrics['val_kl'].append(val_kl)
            
            # 3. Save and Plot
            self.save_checkpoint(val_loss)
            self.plot_metrics()
            
            print(f"End of Epoch {self.current_epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}\n")
            self.current_epoch += 1

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    
    # Dataset args
    parser.add_argument('--train_img_dir', type=str, required=True)
    parser.add_argument('--train_json', type=str, required=True)
    parser.add_argument('--val_img_dir', type=str, required=True)
    parser.add_argument('--val_json', type=str, required=True)
    
    # Training args
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--kl_weight', type=float, default=1e-6)
    parser.add_argument('--resume', action='store_true', help="Resume from latest checkpoint")
    
    args = parser.parse_args()
    
    # Instantiate and run
    trainer = VAETrainer(args)
    trainer.fit()