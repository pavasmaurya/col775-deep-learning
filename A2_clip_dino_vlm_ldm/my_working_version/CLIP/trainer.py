import os
import glob
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
import numpy as np

class CLIPloss(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, text_features, image_features, texts):
        # 1. L2 Normalize the features
        text_features = text_features / text_features.norm(dim=1, keepdim=True)
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        
        # 2. Temperature scaling
        logit_scale = torch.clamp(self.logit_scale.exp(), max=100.0)
        
        # 3. Calculate similarity matrices
        logits_per_image = logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()
        
        # 4. Multi-Target (Soft) Label Generation
        # Compare every tokenized sequence in the batch against every other sequence.
        # This creates a boolean matrix where True means the captions are identical.
        is_identical = (texts.unsqueeze(1) == texts.unsqueeze(0)).all(dim=-1)
        
        # Convert to float and normalize rows so probabilities sum to 1.0
        soft_targets = is_identical.float()
        soft_targets = soft_targets / soft_targets.sum(dim=1, keepdim=True)
        
        # 5. Cross Entropy Loss using soft probabilities
        loss_t2i = F.cross_entropy(logits_per_text, soft_targets)
        loss_i2t = F.cross_entropy(logits_per_image, soft_targets)
        
        return (loss_t2i + loss_i2t) / 2


class CLIPTrainer:
    def __init__(self, text_model, image_model, train_loader, val_loader, device, output_dir="checkpoints", num_epochs=100, lr=5e-4, weight_decay=0.2, warmup_ratio=0.1):
        self.text_model = text_model.to(device)
        self.image_model = image_model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.output_dir = output_dir
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.criterion = CLIPloss().to(device)
        
        params = list(self.text_model.parameters()) + list(self.image_model.parameters()) + list(self.criterion.parameters())
        self.optimizer = optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98), eps=1e-6)
        
        # Calculate total steps for the scheduler
        total_steps = len(train_loader) * num_epochs
        warmup_steps = int(warmup_ratio * total_steps)
        
        # Custom Lambda function for Linear Warmup + Cosine Decay
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))
            
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.scaler = torch.amp.GradScaler('cuda')
        
        self.history = {
            'train_loss': [], 'val_loss': [],
            'val_i2t_r1': [], 'val_i2t_r3': [], 'val_i2t_r5': [],
            'val_t2i_r1': [], 'val_t2i_r3': [], 'val_t2i_r5': []
        }
        
        self.start_epoch = 0
        self._load_latest_checkpoint()

    def _load_latest_checkpoint(self):
        checkpoints = glob.glob(os.path.join(self.output_dir, "checkpoint_epoch_*.pth"))
        if not checkpoints:
            print("No existing checkpoints found. Starting training from scratch.")
            return

        latest_ckpt = max(checkpoints, key=lambda x: int(x.split('_')[-1].split('.')[0]))
        print(f"Found checkpoint: {latest_ckpt}. Resuming training...")
        
        checkpoint = torch.load(latest_ckpt, map_location=self.device)
        
        self.image_model.load_state_dict(checkpoint['image_encoder'])
        self.text_model.load_state_dict(checkpoint['text_encoder'])
        self.criterion.logit_scale.data = checkpoint['logit_scale']
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        self.scaler.load_state_dict(checkpoint['scaler'])
        self.history = checkpoint['history']
        # Backfill new R@3 keys when resuming from older checkpoints
        for k in ('val_i2t_r3', 'val_t2i_r3'):
            self.history.setdefault(k, [])
        self.start_epoch = checkpoint['epoch'] + 1

    def save_checkpoint(self, epoch, avg_r1, is_best=False):
        state = {
            'epoch': epoch,
            'image_encoder': self.image_model.state_dict(),
            'text_encoder': self.text_model.state_dict(),
            'logit_scale': self.criterion.logit_scale.data,
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
            'scaler': self.scaler.state_dict(),
            'history': self.history,
            'avg_r1': avg_r1
        }
        
        epoch_path = os.path.join(self.output_dir, f"checkpoint_epoch_{epoch}.pth")
        torch.save(state, epoch_path)
        
        if is_best:
            best_path = os.path.join(self.output_dir, "best_model.pth")
            torch.save(state, best_path)

    def train_one_epoch(self):
        self.text_model.train()
        self.image_model.train()
        running_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for images, texts in pbar:
            images, texts = images.to(self.device), texts.to(self.device)
            self.optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', dtype=torch.float16):
                text_output = self.text_model(texts)
                image_output = self.image_model(images)
                # Pass texts for soft-label calculation
                loss = self.criterion(text_output, image_output, texts)
        
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(list(self.text_model.parameters()) + list(self.image_model.parameters()), max_norm=1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Step the scheduler per batch, not per epoch
            self.scheduler.step()

            running_loss += loss.item() * images.size(0)
            pbar.set_postfix({'Loss': f"{loss.item():.4f}", 'LR': f"{self.scheduler.get_last_lr()[0]:.2e}"})
            
        return running_loss / len(self.train_loader.dataset)

    def validate(self):
        self.text_model.eval()
        self.image_model.eval()
        running_loss = 0.0
        
        all_image_features = []
        all_text_features = []
        
        with torch.no_grad():
            for images, texts in tqdm(self.val_loader, desc="Validation", leave=False):
                images, texts = images.to(self.device), texts.to(self.device)
                
                with torch.amp.autocast('cuda', dtype=torch.float16):
                    text_output = self.text_model(texts)
                    image_output = self.image_model(images)
                    loss = self.criterion(text_output, image_output, texts)
                
                running_loss += loss.item() * images.size(0)
                
                all_image_features.append(image_output.cpu())
                all_text_features.append(text_output.cpu())
                
        epoch_loss = running_loss / len(self.val_loader.dataset)
        
        image_features = torch.cat(all_image_features)
        text_features = torch.cat(all_text_features)
        
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        similarity = image_features @ text_features.t()
        labels = torch.arange(similarity.shape[0])
        
        i2t_preds = similarity.topk(5, dim=1)[1]
        val_i2t_r1 = (i2t_preds[:, 0] == labels).float().mean().item() * 100
        val_i2t_r3 = (i2t_preds[:, :3] == labels.unsqueeze(1)).any(dim=1).float().mean().item() * 100
        val_i2t_r5 = (i2t_preds == labels.unsqueeze(1)).any(dim=1).float().mean().item() * 100

        t2i_preds = similarity.topk(5, dim=0)[1].t()
        val_t2i_r1 = (t2i_preds[:, 0] == labels).float().mean().item() * 100
        val_t2i_r3 = (t2i_preds[:, :3] == labels.unsqueeze(1)).any(dim=1).float().mean().item() * 100
        val_t2i_r5 = (t2i_preds == labels.unsqueeze(1)).any(dim=1).float().mean().item() * 100

        metrics = {
            'val_loss': epoch_loss,
            'val_i2t_r1': val_i2t_r1, 'val_i2t_r3': val_i2t_r3, 'val_i2t_r5': val_i2t_r5,
            'val_t2i_r1': val_t2i_r1, 'val_t2i_r3': val_t2i_r3, 'val_t2i_r5': val_t2i_r5
        }
        
        return metrics

    def fit(self):
        best_avg_r1 = -1.0 # Initialize based on Recall instead of Loss
        
        for epoch in range(self.start_epoch, self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            print("-" * 50)
            
            train_loss = self.train_one_epoch()
            val_metrics = self.validate()
            
            self.history['train_loss'].append(train_loss)        
            for k, v in val_metrics.items():
                self.history[k].append(v)
            
            avg_r1 = (val_metrics['val_i2t_r1'] + val_metrics['val_t2i_r1']) / 2
            
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['val_loss']:.4f}")
            print(f"Retrieval R@1 -> I2T: {val_metrics['val_i2t_r1']:.1f}% | T2I: {val_metrics['val_t2i_r1']:.1f}% | Avg: {avg_r1:.1f}%")
            print(f"Retrieval R@3 -> I2T: {val_metrics['val_i2t_r3']:.1f}% | T2I: {val_metrics['val_t2i_r3']:.1f}%")
            print(f"Retrieval R@5 -> I2T: {val_metrics['val_i2t_r5']:.1f}% | T2I: {val_metrics['val_t2i_r5']:.1f}%")
            
            # Save based on average Recall@1
            is_best = avg_r1 > best_avg_r1
            if is_best:
                best_avg_r1 = avg_r1
                print(f"--> New best model achieved (Avg R@1: {best_avg_r1:.1f}%)!")
                
            self.save_checkpoint(epoch, avg_r1, is_best)
                
        return self.history