import os
import json
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from model import TextEncoder, ImageEncoder
from preprocessing import SimpleTokenizer, build_transforms, CLEVRDataset
from torch.utils.data import DataLoader


def build_tokenizer_from_train(train_json, max_seq_len):
    with open(train_json, 'r') as f:
        train_data = json.load(f)
    tok = SimpleTokenizer(max_seq_len=max_seq_len)
    tok.fit_on_texts([item.get('caption', '') for item in train_data])
    return tok


@torch.no_grad()
def extract_features(image_model, text_model, loader, device):
    image_feats, text_feats = [], []
    for images, texts in loader:
        images = images.to(device)
        texts = texts.to(device)
        img_out = image_model(images)
        txt_out = text_model(texts)
        img_out = img_out / img_out.norm(dim=-1, keepdim=True)
        txt_out = txt_out / txt_out.norm(dim=-1, keepdim=True)
        image_feats.append(img_out.cpu())
        text_feats.append(txt_out.cpu())
    return torch.cat(image_feats), torch.cat(text_feats)


def recall_at_k(similarity, ks=(1, 3, 5), dim=1):
    """
    similarity[i, j] = score of query i against candidate j.
    Correct candidate for query i is index i (aligned index).
    """
    n = similarity.shape[0]
    labels = torch.arange(n)
    topk = similarity.topk(max(ks), dim=dim)[1]
    if dim == 0:
        topk = topk.t()
    results = {}
    for k in ks:
        hits = (topk[:, :k] == labels.unsqueeze(1)).any(dim=1).float().mean().item() * 100
        results[f"R@{k}"] = hits
    return results


def visualize_retrieval(args, val_annotations, image_feats, text_feats, out_dir, n_queries=6, k=3):
    """
    Save two gallery PNGs:
      - image_to_text_retrieval.png : 6 val images + top-K retrieved captions
      - text_to_image_retrieval.png : 6 val captions + top-K retrieved images
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.RandomState(0)
    idx_sample = rng.choice(len(val_annotations), size=n_queries, replace=False)

    # ---- Image -> Text ----
    fig, axes = plt.subplots(n_queries, 1, figsize=(10, 2.5 * n_queries))
    if n_queries == 1:
        axes = [axes]
    sim_i2t = image_feats @ text_feats.t()
    topk_i2t = sim_i2t.topk(k, dim=1)[1]
    for row, qidx in enumerate(idx_sample):
        ax = axes[row]
        img_name = val_annotations[qidx].get('image', val_annotations[qidx].get('image_filename', ''))
        img_path = os.path.join(args.val_img_dir, img_name)
        img = Image.open(img_path).convert('RGB')
        gt_caption = val_annotations[qidx].get('caption', '')
        retrieved = [val_annotations[topk_i2t[qidx, r].item()].get('caption', '') for r in range(k)]
        top1_correct = topk_i2t[qidx, 0].item() == qidx

        ax.imshow(img)
        ax.axis('off')
        retrieved_text = "\n".join([f"  {r+1}. {c}" for r, c in enumerate(retrieved)])
        title = f"GT: {gt_caption}\n{'OK' if top1_correct else 'MISS'} | Top-{k} retrieved:\n{retrieved_text}"
        ax.set_title(title, fontsize=8, loc='left')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'image_to_text_retrieval.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ---- Text -> Image ----
    sim_t2i = text_feats @ image_feats.t()
    topk_t2i = sim_t2i.topk(k, dim=1)[1]
    fig, axes = plt.subplots(n_queries, k + 1, figsize=(3 * (k + 1), 3 * n_queries))
    if n_queries == 1:
        axes = axes.reshape(1, -1)
    for row, qidx in enumerate(idx_sample):
        q_caption = val_annotations[qidx].get('caption', '')
        # Column 0: show the GT image as context
        gt_name = val_annotations[qidx].get('image', val_annotations[qidx].get('image_filename', ''))
        gt_img = Image.open(os.path.join(args.val_img_dir, gt_name)).convert('RGB')
        axes[row, 0].imshow(gt_img)
        axes[row, 0].axis('off')
        axes[row, 0].set_title(f"Query caption:\n{q_caption}", fontsize=7, loc='left')
        # Columns 1..k: retrieved images
        for col in range(k):
            ridx = topk_t2i[qidx, col].item()
            rname = val_annotations[ridx].get('image', val_annotations[ridx].get('image_filename', ''))
            rimg = Image.open(os.path.join(args.val_img_dir, rname)).convert('RGB')
            axes[row, col + 1].imshow(rimg)
            axes[row, col + 1].axis('off')
            marker = 'OK' if ridx == qidx else ''
            axes[row, col + 1].set_title(f"Rank {col+1} {marker}", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'text_to_image_retrieval.png'), dpi=150, bbox_inches='tight')
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights_path', type=str, required=True)
    parser.add_argument('--train_json', type=str, required=True,
                        help="Training captions file (used to fit tokenizer vocabulary)")
    parser.add_argument('--val_json', type=str, required=True)
    parser.add_argument('--val_img_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./eval_outputs')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--max_seq_len', type=int, default=77)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    # Tokenizer and data
    tokenizer = build_tokenizer_from_train(args.train_json, args.max_seq_len)
    with open(args.val_json, 'r') as f:
        val_annotations = json.load(f)
    val_ds = CLEVRDataset(args.val_img_dir, val_annotations, tokenizer, transform=build_transforms(is_train=False))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Models
    image_model = ImageEncoder().to(device).eval()
    text_model = TextEncoder(vocab_size=len(tokenizer), max_seq_len=args.max_seq_len).to(device).eval()
    ckpt = torch.load(args.weights_path, map_location=device, weights_only=False)
    image_model.load_state_dict(ckpt['image_encoder'])
    text_model.load_state_dict(ckpt['text_encoder'])

    # Extract features
    image_feats, text_feats = extract_features(image_model, text_model, val_loader, device)
    similarity = image_feats @ text_feats.t()

    # Metrics
    i2t = recall_at_k(similarity, ks=(1, 3, 5), dim=1)       # query row i, candidates are texts
    t2i = recall_at_k(similarity, ks=(1, 3, 5), dim=0)       # query column j, candidates are images

    print("\n=== Cross-Modal Retrieval (CLIP, val split) ===")
    print(f"Image -> Text : R@1={i2t['R@1']:.2f}% | R@3={i2t['R@3']:.2f}% | R@5={i2t['R@5']:.2f}%")
    print(f"Text  -> Image: R@1={t2i['R@1']:.2f}% | R@3={t2i['R@3']:.2f}% | R@5={t2i['R@5']:.2f}%")

    with open(os.path.join(args.output_dir, 'retrieval_metrics.json'), 'w') as f:
        json.dump({'image_to_text': i2t, 'text_to_image': t2i}, f, indent=2)

    # Qualitative
    visualize_retrieval(args, val_annotations, image_feats, text_feats, args.output_dir)
    print(f"Saved qualitative galleries and metrics to {args.output_dir}")


if __name__ == '__main__':
    main()
