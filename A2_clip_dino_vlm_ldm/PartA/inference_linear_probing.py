import argparse
import json
import os

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader

LABEL_VOCAB = ['gray', 'red', 'blue', 'green', 'brown', 'purple', 'cyan', 'yellow']
DINO_COUNT_OFFSET = 3

TRANSFORM = T.Compose([
    T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


class InferenceDataset(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        img = Image.open(ex['image_path']).convert('RGB')
        return TRANSFORM(img), ex['image_filename']


def load_dino_backbone(model_dir, model_type):
    from ViT_BackBone import ViT
    backbone = ViT(embed_dim=384, patch_size=16, image_size=224)
    ckpt = torch.load(os.path.join(model_dir, 'dino_backbone.pth'), map_location='cpu', weights_only=False)
    key = 'student_backbone' if model_type == 'dino_student' else 'teacher_backbone'
    state = {k.replace('module.', ''): v for k, v in ckpt[key].items()}
    backbone.load_state_dict(state)
    return backbone


def load_clip_image_encoder(model_dir):
    from clip_model import ImageEncoder
    encoder = ImageEncoder()
    ckpt = torch.load(os.path.join(model_dir, 'clip_model.pth'), map_location='cpu', weights_only=False)
    encoder.load_state_dict(ckpt['image_encoder'])
    return encoder


def load_probe(model_dir, model_type, pooling_type, task):
    path = os.path.join(model_dir, f'probe_{model_type}_{pooling_type}_{task}.pth')
    state = torch.load(path, map_location='cpu', weights_only=False)
    in_dim = state['weight'].shape[1]
    out_dim = state['weight'].shape[0]
    probe = nn.Linear(in_dim, out_dim)
    probe.load_state_dict(state)
    return probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', required=True, choices=['clip', 'dino_student', 'dino_teacher'])
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--pooling_type', required=True, choices=['cls', 'gap'])
    parser.add_argument('--probe_task', required=True, choices=['count', 'color'])
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--output_file', required=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if args.model_type == 'clip':
        backbone = load_clip_image_encoder(args.model_dir).to(device).eval()
    else:
        backbone = load_dino_backbone(args.model_dir, args.model_type).to(device).eval()

    probe = load_probe(args.model_dir, args.model_type, args.pooling_type, args.probe_task).to(device).eval()

    with open(args.data_path) as f:
        raw = json.load(f)
    examples = raw['examples'] if isinstance(raw, dict) else raw

    loader = DataLoader(InferenceDataset(examples), batch_size=64, shuffle=False,
                        num_workers=4, pin_memory=True)

    results = {}
    with torch.no_grad():
        for imgs, filenames in loader:
            imgs = imgs.to(device)
            if args.model_type == 'clip':
                feats = backbone(imgs, return_features=True)
            else:
                feats = backbone(imgs)

            if args.pooling_type == 'cls':
                feats = feats[:, 0]
            else:
                feats = feats[:, 1:].mean(dim=1)

            logits = probe(feats)

            if args.probe_task == 'count':
                preds = logits.argmax(dim=1).cpu().tolist()
                if args.model_type == 'clip':
                    preds = [int(p) for p in preds]
                else:
                    preds = [int(p) + DINO_COUNT_OFFSET for p in preds]
                for fname, pred in zip(filenames, preds):
                    results[fname] = pred
            else:
                preds = (logits.sigmoid() > 0.5).cpu()
                for fname, pred_vec in zip(filenames, preds):
                    results[fname] = [LABEL_VOCAB[i] for i, v in enumerate(pred_vec) if v.item()]

    out_dir = os.path.dirname(os.path.abspath(args.output_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_file, 'w') as f:
        json.dump(results, f)


if __name__ == '__main__':
    main()
