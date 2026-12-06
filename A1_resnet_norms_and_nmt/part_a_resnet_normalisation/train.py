import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


class ResNetTrainer:
    def __init__(self, model, train_loader, val_loader, device, num_epochs=100):
        self.net = model.to(device)
        self.train_data = train_loader
        self.val_data = val_loader
        self.device = device
        self.epochs = num_epochs

        self.loss_fn = nn.CrossEntropyLoss()

        self.opt = optim.SGD(
            self.net.parameters(),
            lr=0.05,
            momentum=0.9,
            weight_decay=1e-4
        )

        self.lr_sched = optim.lr_scheduler.CosineAnnealingLR(
            self.opt,
            T_max=num_epochs,
            eta_min=1e-5
        )

        self.logs = {
            'train_loss': [], 'train_acc': [], 'train_micro_f1': [], 'train_macro_f1': [],
            'val_loss': [], 'val_acc': [], 'val_micro_f1': [], 'val_macro_f1': []
        }

    def _metrics(self, targets, preds):
        acc = accuracy_score(targets, preds)
        micro = f1_score(targets, preds, average='micro')
        macro = f1_score(targets, preds, average='macro')
        return acc, micro, macro

    def train_one_epoch(self):
        self.net.train()
        total_loss = 0.0
        preds_all, targets_all = [], []

        loader = tqdm(self.train_data, desc="Train", leave=False, file=sys.stdout)

        for batch in loader:
            x, y = batch
            x, y = x.to(self.device), y.to(self.device)

            self.opt.zero_grad()

            out = self.net(x)
            loss = self.loss_fn(out, y)

            loss.backward()
            self.opt.step()

            total_loss += loss.item() * x.size(0)

            pred = out.argmax(dim=1)
            preds_all.extend(pred.cpu().numpy())
            targets_all.extend(y.cpu().numpy())

            loader.set_postfix(loss=f"{loss.item():.4f}")

        epoch_loss = total_loss / len(self.train_data.dataset)
        acc, micro, macro = self._metrics(targets_all, preds_all)

        return epoch_loss, acc, micro, macro

    def validate(self):
        self.net.eval()
        total_loss = 0.0
        preds_all, targets_all = [], []

        with torch.no_grad():
            for x, y in tqdm(self.val_data, desc="Val", leave=False, file=sys.stdout):
                x, y = x.to(self.device), y.to(self.device)

                out = self.net(x)
                loss = self.loss_fn(out, y)

                total_loss += loss.item() * x.size(0)

                pred = out.argmax(dim=1)
                preds_all.extend(pred.cpu().numpy())
                targets_all.extend(y.cpu().numpy())

        epoch_loss = total_loss / len(self.val_data.dataset)
        acc, micro, macro = self._metrics(targets_all, preds_all)

        return epoch_loss, acc, micro, macro

    def fit(self, save_path="best_model.pth", resume_path="latest_checkpoint.pth"):
        start_ep = 0
        best_acc = 0.0

        patience = 15
        wait = 0

        if os.path.exists(resume_path):
            print(f"Resuming from {resume_path}")
            ckpt = torch.load(resume_path)

            self.net.load_state_dict(ckpt['model_state_dict'])
            self.opt.load_state_dict(ckpt['optimizer_state_dict'])
            self.lr_sched.load_state_dict(ckpt['scheduler_state_dict'])

            start_ep = ckpt['epoch'] + 1
            best_acc = ckpt['best_val_acc']
            self.logs = ckpt['history']
            wait = ckpt.get('patience_counter', 0)

        for ep in range(start_ep, self.epochs):
            print(f"\nEpoch {ep+1}/{self.epochs}")
            print("-" * 25)

            tr_loss, tr_acc, tr_micro, tr_macro = self.train_one_epoch()
            va_loss, va_acc, va_micro, va_macro = self.validate()

            self.lr_sched.step()

            self.logs['train_loss'].append(tr_loss)
            self.logs['train_acc'].append(tr_acc)
            self.logs['train_micro_f1'].append(tr_micro)
            self.logs['train_macro_f1'].append(tr_macro)

            self.logs['val_loss'].append(va_loss)
            self.logs['val_acc'].append(va_acc)
            self.logs['val_micro_f1'].append(va_micro)
            self.logs['val_macro_f1'].append(va_macro)

            print(f"Train Loss: {tr_loss:.4f} | Acc: {tr_acc:.4f}")
            print(f"Val   Loss: {va_loss:.4f} | Acc: {va_acc:.4f}")

            if va_acc > best_acc:
                best_acc = va_acc
                wait = 0
                torch.save(self.net.state_dict(), save_path)
                print(f"Saved best model ({best_acc:.4f})")
            else:
                wait += 1
                print(f"No improvement ({wait}/{patience})")

            state = {
                'epoch': ep,
                'model_state_dict': self.net.state_dict(),
                'optimizer_state_dict': self.opt.state_dict(),
                'scheduler_state_dict': self.lr_sched.state_dict(),
                'best_val_acc': best_acc,
                'history': self.logs,
                'patience_counter': wait
            }
            torch.save(state, resume_path)

            if wait >= patience:
                print(f"\nEarly stopping triggered after {patience} epochs without improvement")
                break

        return self.logs