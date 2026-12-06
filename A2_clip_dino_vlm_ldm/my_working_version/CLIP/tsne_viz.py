import os
import json
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.manifold import TSNE

from model import ImageEncoder


class FrozenEmbeddingDataset(Dataset):
    """Loads image + object-count label from the Part_Aa counting JSON."""
    def __init__(self, json_path, img_dir, transform):
        with open(json_path, 'r') as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get('examples', data.get('annotations', []))
        self.data = data
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_name = item.get('image_filename', item.get('image', ''))
        img = Image.open(os.path.join(self.img_dir, img_name)).convert('RGB')
        img = self.transform(img)
        label = int(item.get('label', item.get('object_count', 0)))
        return img, label


@torch.no_grad()
def extract_embeddings(encoder, loader, device, mode='cls'):
    feats, labels = [], []
    for images, lbls in loader:
        images = images.to(device)
        out = encoder(images, return_features=True)   # (B, 197, 384)
        if mode == 'gap':
            feat = out[:, 1:, :].mean(dim=1)
        else:
            feat = out[:, 0, :]
        feats.append(feat.cpu())
        labels.append(lbls)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def plot_tsne(emb2d, labels, title, out_path):
    plt.figure(figsize=(8, 7))
    unique = sorted(np.unique(labels).tolist())
    cmap = plt.get_cmap('tab20', len(unique))
    for i, c in enumerate(unique):
        mask = labels == c
        plt.scatter(emb2d[mask, 0], emb2d[mask, 1], s=6, alpha=0.65,
                    color=cmap(i), label=f"{c} objects")
    plt.legend(markerscale=2, fontsize=8, loc='best', ncol=2)
    plt.title(title)
    plt.xlabel('t-SNE dim 1'); plt.ylabel('t-SNE dim 2')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights_path', type=str, required=True,
                        help="CLIP checkpoint with 'image_encoder' key")
    parser.add_argument('--train_img_dir', type=str, required=True)
    parser.add_argument('--train_count_json', type=str, required=True,
                        help="Path to clevr_count_train.json in Part_Aa")
    parser.add_argument('--output_dir', type=str, default='./eval_outputs')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--max_samples', type=int, default=70000,
                        help="Limit to at most N samples for tractable t-SNE")
    parser.add_argument('--tag', type=str, default='clip',
                        help="File-name prefix: clip / dino_student / dino_teacher")
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    ds = FrozenEmbeddingDataset(args.train_count_json, args.train_img_dir, tfm)
    if args.max_samples and args.max_samples < len(ds):
        ds.data = ds.data[:args.max_samples]
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    encoder = ImageEncoder().to(device).eval()
    ckpt = torch.load(args.weights_path, map_location=device, weights_only=False)
    state = ckpt['image_encoder'] if 'image_encoder' in ckpt else ckpt
    encoder.load_state_dict(state)

    for mode in ('cls', 'gap'):
        print(f"[{args.tag}] Extracting {mode.upper()} embeddings for {len(ds)} images...")
        feats, labels = extract_embeddings(encoder, loader, device, mode=mode)
        print(f"  -> {feats.shape}. Running t-SNE...")
        # For a 70K scatter plot, PCA-init + reasonable perplexity keeps runtime sane
        tsne = TSNE(n_components=2, perplexity=30, init='pca',
                    learning_rate='auto', random_state=0)
        emb2d = tsne.fit_transform(feats)
        out_path = os.path.join(args.output_dir, f"tsne_{args.tag}_{mode}.png")
        plot_tsne(emb2d, labels, f"t-SNE ({args.tag.upper()} / {mode.upper()}) colored by object count", out_path)
        print(f"  saved {out_path}")


if __name__ == '__main__':
    main()
