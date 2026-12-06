import argparse
import os

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader

TRANSFORM = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


class ImageFolderDataset(Dataset):
    def __init__(self, image_dir):
        self.image_dir = image_dir
        self.filenames = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img = Image.open(os.path.join(self.image_dir, fname)).convert('RGB')
        return TRANSFORM(img), fname


class CaptionDataset(Dataset):
    def __init__(self, examples, tokenizer, max_seq_len=77):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        tokens = self.tokenizer(
            ex['caption'],
            padding='max_length',
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors='pt',
        )
        return tokens['input_ids'].squeeze(0), ex['image_filename']


def load_models(model_dir, device):
    from model import VAE, ConditionalUNet, LatentDiffusion

    vae = VAE(in_channels=3, latent_channels=4).to(device)
    vae_ckpt = torch.load(os.path.join(model_dir, 'vae.pth'), map_location=device, weights_only=False)
    vae.load_state_dict(vae_ckpt['model_state_dict'])
    vae.eval()

    unet = ConditionalUNet(in_channels=4, text_embed_dim=512)
    ldm = LatentDiffusion(unet, timesteps=500).to(device)
    ldm_ckpt = torch.load(os.path.join(model_dir, 'ldm.pth'), map_location=device, weights_only=False)
    ldm.load_state_dict(ldm_ckpt['model_state_dict'])
    ldm.eval()

    stats = torch.load(os.path.join(model_dir, 'latent_stats.pt'), map_location=device, weights_only=False)
    latent_mean = stats['mean'].to(device)
    latent_std = stats['std'].to(device)

    return vae, ldm, latent_mean, latent_std


def load_clip_text_encoder(model_dir, device):
    from transformers import CLIPTextModel, CLIPTokenizer
    clip_dir = os.path.join(model_dir, 'clip_text_encoder')
    if os.path.isdir(clip_dir):
        model = CLIPTextModel.from_pretrained(clip_dir).to(device).eval()
        tokenizer = CLIPTokenizer.from_pretrained(clip_dir)
    else:
        model = CLIPTextModel.from_pretrained('openai/clip-vit-base-patch32').to(device).eval()
        tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    return model, tokenizer


def save_tensor_as_png(tensor, path):
    img = (tensor.clamp(-1, 1) + 1.0) / 2.0
    img = img.squeeze(0).permute(1, 2, 0).cpu().float().numpy()
    img = (img * 255).clip(0, 255).astype('uint8')
    Image.fromarray(img).save(path)


@torch.no_grad()
def run_reconstruct(vae, data_path, output_dir, device, batch_size=32):
    loader = DataLoader(ImageFolderDataset(data_path), batch_size=batch_size,
                        shuffle=False, num_workers=4)
    for imgs, fnames in loader:
        imgs = imgs.to(device)
        recon, _, _ = vae(imgs)
        for recon_img, fname in zip(recon, fnames):
            save_tensor_as_png(recon_img.unsqueeze(0), os.path.join(output_dir, fname))


@torch.no_grad()
def run_generate(vae, ldm, text_model, tokenizer, latent_mean, latent_std,
                 data_path, output_dir, device, guidance_scale=1.5, batch_size=16):
    import json
    with open(data_path) as f:
        examples = json.load(f)

    dataset = CaptionDataset(examples, tokenizer)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    betas = ldm.betas
    alphas = 1.0 - betas
    alphas_cumprod = ldm.alphas_cumprod
    timesteps = ldm.timesteps
    null_emb = ldm.null_embedding

    for input_ids, fnames in loader:
        bs = input_ids.shape[0]
        input_ids = input_ids.to(device)
        with torch.no_grad():
            text_context = text_model(input_ids).last_hidden_state

        z_t = torch.randn((bs, 4, 16, 16), device=device)
        null_context = null_emb.repeat(bs, 1, 1)

        for i in reversed(range(timesteps)):
            t = torch.full((bs,), i, device=device, dtype=torch.long)
            z_double = torch.cat([z_t, z_t], dim=0)
            t_double = torch.cat([t, t], dim=0)
            ctx_double = torch.cat([text_context, null_context], dim=0)
            eps = ldm.unet(z_double, t_double, ctx_double)
            eps_cond, eps_uncond = eps.chunk(2)
            eps_cfg = (1.0 + guidance_scale) * eps_cond - guidance_scale * eps_uncond

            alpha_t = alphas[i]
            acp_t = alphas_cumprod[i]
            beta_t = betas[i]
            acp_prev = alphas_cumprod[i - 1] if i > 0 else torch.ones_like(acp_t)

            x0_pred = (z_t - (1.0 - acp_t).sqrt() * eps_cfg) / acp_t.sqrt()
            x0_pred = x0_pred.clamp(-3.0, 3.0)
            coef_x0 = acp_prev.sqrt() * beta_t / (1.0 - acp_t)
            coef_zt = alpha_t.sqrt() * (1.0 - acp_prev) / (1.0 - acp_t)
            z_t = coef_x0 * x0_pred + coef_zt * z_t
            if i > 0:
                sigma2 = ((1.0 - acp_prev) / (1.0 - acp_t)) * beta_t
                z_t = z_t + sigma2.sqrt() * torch.randn_like(z_t)

        z0 = z_t * latent_std + latent_mean
        imgs = vae.decode(z0)
        for img, fname in zip(imgs, fnames):
            save_tensor_as_png(img.unsqueeze(0), os.path.join(output_dir, fname))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--task', required=True, choices=['reconstruct', 'generate'])
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vae, ldm, latent_mean, latent_std = load_models(args.model_dir, device)

    if args.task == 'reconstruct':
        run_reconstruct(vae, args.data_path, args.output_dir, device)
    else:
        text_model, tokenizer = load_clip_text_encoder(args.model_dir, device)
        run_generate(vae, ldm, text_model, tokenizer, latent_mean, latent_std,
                     args.data_path, args.output_dir, device)


if __name__ == '__main__':
    main()
