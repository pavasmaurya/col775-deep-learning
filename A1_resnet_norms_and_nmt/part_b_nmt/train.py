import os
import math
import json
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import sacrebleu
import sys


def tf_schedule(epoch, k=8.0):
    return k / (k + math.exp(epoch / k))


class SeqTrainer:
    def __init__(self, model, train_loader, val_loader, tokenizer, device, lr=1e-3):
        self.net = model.to(device)
        self.train_data = train_loader
        self.val_data = val_loader
        self.tokenizer = tokenizer
        self.device = device

        self.pad_idx = tokenizer.pad_token_id

        self.loss_fn = nn.CrossEntropyLoss(ignore_index=self.pad_idx)

        self.opt = optim.AdamW(self.net.parameters(), lr=lr)

        self.lr_sched = optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, mode='min', factor=0.5, patience=3, verbose=True
        )

        self.logs = {
            'train_loss': [], 'val_loss': [], 'tf_ratio': [],
            'val_bleu': [], 'val_chrf': [], 'val_ter': []
        }

    def train_step(self, tf_ratio):
        self.net.train()
        total = 0.0

        loader = tqdm(self.train_data, desc="Train", leave=False, file=sys.stdout)

        for batch in loader:
            src, tgt, mask = batch
            src = src.to(self.device)
            tgt = tgt.to(self.device)
            mask = mask.to(self.device) if mask is not None else None

            self.opt.zero_grad()

            out = self.net(src, tgt, src_mask=mask, teacher_ratio=tf_ratio)

            vocab_dim = out.size(-1)
            logits = out[:, 1:].reshape(-1, vocab_dim)
            targets = tgt[:, 1:].reshape(-1)

            loss = self.loss_fn(logits, targets)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)

            self.opt.step()
            total += loss.item()

            loader.set_postfix(loss=f"{loss.item():.4f}")

        return total / len(self.train_data)

    def _decode(self, seq):
        tokens = []
        for idx in seq:
            if idx == self.tokenizer.eos_token_id:
                break
            if idx not in (self.pad_idx, self.tokenizer.bos_token_id):
                tokens.append(int(idx))
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def validate(self):
        self.net.eval()
        total = 0.0

        preds, refs = [], []

        with torch.no_grad():
            for src, tgt, mask in tqdm(self.val_data, desc="Val", leave=False, file=sys.stdout):
                src = src.to(self.device)
                tgt = tgt.to(self.device)
                mask = mask.to(self.device) if mask is not None else None

                out = self.net(src, tgt, src_mask=mask, teacher_ratio=0.0)

                vocab_dim = out.size(-1)
                logits = out[:, 1:].reshape(-1, vocab_dim)
                targets = tgt[:, 1:].reshape(-1)

                loss = self.loss_fn(logits, targets)
                total += loss.item()

                pred_ids = out[:, 1:].argmax(dim=-1).cpu().numpy()
                tgt_ids = tgt[:, 1:].cpu().numpy()

                for p, t in zip(pred_ids, tgt_ids):
                    preds.append(self._decode(p))
                    refs.append(self._decode(t))

        bleu = sacrebleu.corpus_bleu(preds, [refs]).score
        chrf = sacrebleu.corpus_chrf(preds, [refs]).score
        ter = sacrebleu.corpus_ter(preds, [refs]).score

        return total / len(self.val_data), bleu, chrf, ter

    def _resume(self, path):
        if not os.path.isfile(path):
            return 0

        print(f"Resume: {path}")
        ckpt = torch.load(path, map_location=self.device)

        self.net.load_state_dict(ckpt['model_state'])
        self.opt.load_state_dict(ckpt['optimizer_state'])
        self.lr_sched.load_state_dict(ckpt['scheduler_state'])
        self.logs = ckpt['history']

        return ckpt['epoch'] + 1

    def fit(self, epochs, name, use_schedule=False, fixed_tf=0.6, resume_path=None):
        start = 0

        os.makedirs("weights", exist_ok=True)
        os.makedirs("histories", exist_ok=True)

        if resume_path:
            start = self._resume(resume_path)

        for ep in range(start, epochs):
            tf_ratio = tf_schedule(ep) if use_schedule else fixed_tf
            self.logs['tf_ratio'].append(tf_ratio)

            tr_loss = self.train_step(tf_ratio)
            val_loss, bleu, chrf, ter = self.validate()

            self.lr_sched.step(val_loss)

            self.logs['train_loss'].append(tr_loss)
            self.logs['val_loss'].append(val_loss)
            self.logs['val_bleu'].append(bleu)
            self.logs['val_chrf'].append(chrf)
            self.logs['val_ter'].append(ter)

            print(f"Epoch {ep:02} | TF {tf_ratio:.3f}")
            print(f"  Train {tr_loss:.3f} | Val {val_loss:.3f}")
            print(f"  BLEU {bleu:.2f} | chrF {chrf:.2f} | TER {ter:.2f}")

            state = {
                'epoch': ep,
                'model_state': self.net.state_dict(),
                'optimizer_state': self.opt.state_dict(),
                'scheduler_state': self.lr_sched.state_dict(),
                'history': self.logs
            }

            torch.save(state, f"weights/{name}_checkpoint.pth")

            with open(f"histories/{name}_history.json", "w") as f:
                json.dump(self.logs, f, indent=4)

        return self.logs