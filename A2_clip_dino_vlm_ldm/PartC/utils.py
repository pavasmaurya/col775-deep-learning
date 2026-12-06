import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset import CLEVRDiffusionDataset 
from model import VAE

def compute_and_save_latent_stats(vae_weights_path, dataloader, device='cuda'):
    print("=== Starting Latent Statistics Pre-computation ===")
    
    vae = VAE(in_channels=3, latent_channels=4).to(device)
    ckpt = torch.load(vae_weights_path, map_location=device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    vae.load_state_dict(state_dict)
    vae.eval()

    all_latents = []

    print("Extracting latents from the training set...")
    with torch.no_grad():
        for images, _ in tqdm(dataloader):
            images = images.to(device)
            
            _, mu, _ = vae(images)
            
            all_latents.append(mu.cpu())

    all_latents = torch.cat(all_latents, dim=0)
    
    latent_mean = all_latents.mean(dim=[0, 2, 3], keepdim=True)
    latent_std = all_latents.std(dim=[0, 2, 3], keepdim=True)

    print(f"Computed Mean: {latent_mean.squeeze().tolist()}")
    print(f"Computed Std:  {latent_std.squeeze().tolist()}")

    stats = {
        'mean': latent_mean,
        'std': latent_std
    }
    torch.save(stats, 'latent_stats.pt')
    print("Saved successfully to 'latent_stats.pt'!")

if __name__ == "__main__":
    import argparse
    from dataset import create_diffusion_dataloaders
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_img_dir', type=str, required=True)
    parser.add_argument('--train_json', type=str, required=True)
    parser.add_argument('--weights', type=str, default='checkpoints/vae_best.pth')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    train_loader, _, _ = create_diffusion_dataloaders(
        train_img_dir=args.train_img_dir,
        train_json_path=args.train_json,
        val_img_dir=args.train_img_dir, 
        val_json_path=args.train_json,
        batch_size=64
    )
    
    compute_and_save_latent_stats(args.weights, train_loader, device)