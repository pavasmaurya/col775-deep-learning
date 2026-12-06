import argparse
import json
import os

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader

CLIP_TRANSFORM = T.Compose([
    T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711]),
])


class ImageDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        img = Image.open(ex['image_path']).convert('RGB')
        return CLIP_TRANSFORM(img), ex['image_filename'], ex['caption']


def load_clip(model_dir):
    from clip_model import ImageEncoder, TextEncoder
    from clip_preprocessing import SimpleTokenizer

    ckpt = torch.load(os.path.join(model_dir, 'clip_model.pth'), map_location='cpu', weights_only=False)

    image_enc = ImageEncoder()
    image_enc.load_state_dict(ckpt['image_encoder'])

    with open(os.path.join(model_dir, 'tokenizer_vocab.json')) as f:
        vocab_data = json.load(f)
    tokenizer = SimpleTokenizer(max_seq_len=77)
    tokenizer.vocab = vocab_data['vocab']
    tokenizer.inverse_vocab = {int(k): v for k, v in vocab_data['inverse_vocab'].items()}
    tokenizer.is_fitted = True

    text_enc = TextEncoder(vocab_size=len(tokenizer.vocab))
    text_enc.load_state_dict(ckpt['text_encoder'])

    return image_enc, text_enc, tokenizer


@torch.no_grad()
def encode_images(image_enc, loader, device):
    all_emb, all_fnames, all_captions = [], [], []
    for imgs, fnames, captions in loader:
        emb = F.normalize(image_enc(imgs.to(device)), dim=-1)
        all_emb.append(emb.cpu())
        all_fnames.extend(fnames)
        all_captions.extend(captions)
    return torch.cat(all_emb, dim=0), all_fnames, all_captions


@torch.no_grad()
def encode_texts(text_enc, captions, tokenizer, device, batch_size=256):
    all_emb = []
    for i in range(0, len(captions), batch_size):
        batch = captions[i:i + batch_size]
        tokens = torch.stack([tokenizer.encode(c) for c in batch]).to(device)
        emb = F.normalize(text_enc(tokens), dim=-1)
        all_emb.append(emb.cpu())
    return torch.cat(all_emb, dim=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', required=True, choices=['clip'])
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--retrieval_task', required=True, choices=['i2t', 't2i'])
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--output_file', required=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    image_enc, text_enc, tokenizer = load_clip(args.model_dir)
    image_enc = image_enc.to(device).eval()
    text_enc = text_enc.to(device).eval()

    with open(args.data_path) as f:
        examples = json.load(f)

    loader = DataLoader(ImageDataset(examples), batch_size=128, shuffle=False,
                        num_workers=4, pin_memory=True)
    img_emb, img_fnames, captions = encode_images(image_enc, loader, device)
    txt_emb = encode_texts(text_enc, captions, tokenizer, device)

    sim = img_emb.to(device) @ txt_emb.to(device).t()

    results = {}
    if args.retrieval_task == 'i2t':
        for i, fname in enumerate(img_fnames):
            top3 = sim[i].topk(3).indices.cpu().tolist()
            results[fname] = [captions[j] for j in top3]
    else:
        sim_t2i = sim.t()
        for j, caption in enumerate(captions):
            top3 = sim_t2i[j].topk(3).indices.cpu().tolist()
            results[caption] = [img_fnames[k] for k in top3]

    out_dir = os.path.dirname(os.path.abspath(args.output_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_file, 'w') as f:
        json.dump(results, f)


if __name__ == '__main__':
    main()
