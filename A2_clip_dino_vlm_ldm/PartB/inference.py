import argparse
import json
import os
import re

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

LLM_NAME = 'Qwen/Qwen3-4B-Instruct-2507'
DINO_DIM = 384

IMAGE_TRANSFORM = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class MLPProjector(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim * 2),
            nn.GELU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def load_dino_backbone(model_dir):
    from ViT_BackBone import ViT
    backbone = ViT(embed_dim=DINO_DIM, patch_size=16, image_size=224)
    ckpt = torch.load(os.path.join(model_dir, 'dino_final.pth'), map_location='cpu', weights_only=False)
    state = {k.replace('module.', ''): v for k, v in ckpt['student_backbone'].items()}
    backbone.load_state_dict(state)
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


def load_model(model_dir, device):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import get_peft_model, LoraConfig, TaskType

    vision_encoder = load_dino_backbone(model_dir).to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'

    llm = AutoModelForCausalLM.from_pretrained(LLM_NAME, torch_dtype=torch.bfloat16, trust_remote_code=True)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16, lora_alpha=32,
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        lora_dropout=0.05, bias='none',
    )
    llm = get_peft_model(llm, lora_cfg)

    stage2 = torch.load(os.path.join(model_dir, 'vlm_stage2.pth'), map_location='cpu', weights_only=False)
    llm.load_state_dict(stage2['lora'], strict=False)
    llm = llm.to(device).eval()

    projector = MLPProjector(DINO_DIM, llm.config.hidden_size)
    projector.load_state_dict(stage2['projector'])
    projector = projector.to(device).eval()

    return vision_encoder, llm, projector, tokenizer


def clean_text(text):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return text.strip()


def extract_answer(text):
    text = clean_text(text)
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    if not lines:
        return '', ''
    first_words = lines[0].split()
    answer = first_words[0].rstrip('.,;:!?') if first_words else ''
    return text, answer


@torch.no_grad()
def run_inference(vision_encoder, llm, projector, tokenizer, questions, device):
    llm_dtype = next(llm.parameters()).dtype
    results = {}

    for q in questions:
        q_idx = str(q['question_index'])
        img = Image.open(q['image_path']).convert('RGB')
        img_t = IMAGE_TRANSFORM(img).unsqueeze(0).to(device)

        with torch.no_grad():
            patch = vision_encoder.get_patch_tokens(img_t.float())
        vis = projector(patch).to(llm_dtype)
        N = vis.shape[1]

        prompt = f"Question: {q['question']}\nAnswer:"
        enc = tokenizer([prompt], return_tensors='pt', padding=False,
                        truncation=True, max_length=256, add_special_tokens=True).to(device)
        p_emb = llm.get_input_embeddings()(enc.input_ids).to(llm_dtype)

        inputs_embeds = torch.cat([vis, p_emb], dim=1)
        attn_mask = torch.cat([
            torch.ones(1, N, dtype=torch.long, device=device),
            enc.attention_mask,
        ], dim=1)

        out_ids = llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        raw = tokenizer.batch_decode(out_ids, skip_special_tokens=True)[0]
        reasoning, answer = extract_answer(raw)
        results[q_idx] = {'reasoning': reasoning, 'answer': answer}

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', required=True)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--output_file', required=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vision_encoder, llm, projector, tokenizer = load_model(args.model_dir, device)

    with open(args.data_path) as f:
        data = json.load(f)

    results = run_inference(vision_encoder, llm, projector, tokenizer, data['questions'], device)

    out_dir = os.path.dirname(os.path.abspath(args.output_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_file, 'w') as f:
        json.dump(results, f)


if __name__ == '__main__':
    main()
