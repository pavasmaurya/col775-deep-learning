import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
# Import your dataset and VAE here
from dataset import CLEVRDiffusionDataset 
from model import VAE

def compute_and_save_latent_stats(vae_weights_path, dataloader, device='cuda'):
    print("=== Starting Latent Statistics Pre-computation ===")
    
    # 1. Load the fully trained VAE
    vae = VAE(in_channels=3, latent_channels=4).to(device)
    ckpt = torch.load(vae_weights_path, map_location=device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    vae.load_state_dict(state_dict)
    vae.eval() # CRITICAL: Turn off gradients and dropout

    all_latents = []

    # 2. Extract latents for the entire dataset
    print("Extracting latents from the training set...")
    with torch.no_grad():
        for images, _ in tqdm(dataloader):
            images = images.to(device)
            
            # We just want the deterministic mean (mu) of the latent space, 
            # not the noisy reparameterized 'z'
            _, mu, _ = vae(images)
            
            # Move to CPU to save GPU memory
            all_latents.append(mu.cpu())

    # 3. Concatenate into one massive tensor: (70000, 4, 16, 16)
    all_latents = torch.cat(all_latents, dim=0)
    
    # 4. Compute Global Channel-wise Statistics
    # We want to normalize each of the 4 latent channels independently.
    # We compute the mean and std over the Batch (0), Height (2), and Width (3) dimensions.
    latent_mean = all_latents.mean(dim=[0, 2, 3], keepdim=True) # Shape: (1, 4, 1, 1)
    latent_std = all_latents.std(dim=[0, 2, 3], keepdim=True)   # Shape: (1, 4, 1, 1)

    print(f"Computed Mean: {latent_mean.squeeze().tolist()}")
    print(f"Computed Std:  {latent_std.squeeze().tolist()}")

    # 5. Save to disk so train.py can load it instantly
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
    
    # We don't need validation data to compute training stats, 
    # but the function expects both. We can just pass the train dir twice.
    train_loader, _, _ = create_diffusion_dataloaders(
        train_img_dir=args.train_img_dir,
        train_json_path=args.train_json,
        val_img_dir=args.train_img_dir, 
        val_json_path=args.train_json,
        batch_size=64
    )
    
    compute_and_save_latent_stats(args.weights, train_loader, device)