import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from sklearn.metrics import f1_score
import numpy as np

class ProbeTrainer:
    def __init__(
        self, 
        model, 
        train_loader, 
        val_loader, 
        device, 
        task, 
        output_dir="./probe_checkpoints", 
        lr=1e-3, 
        epochs=50
    ):
        """
        Args:
            model: The LinearProbe model (contains frozen encoder + active linear layer).
            task: String, either 'count' or 'color'.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.task = task.lower()
        self.output_dir = output_dir
        self.epochs = epochs
        
        os.makedirs(self.output_dir, exist_ok=True)

        # 1. Strict Optimizer Setup (Assignment Requirement)
        # filter() ensures we ONLY pass the linear layer's parameters to the optimizer,
        # guaranteeing the vision encoder stays completely frozen.
        active_params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = AdamW(active_params, lr=lr, weight_decay=1e-4)

        # 2. Dynamic Task Configuration
        if self.task == 'count':
            # Multi-class classification (Predicting exactly 1 number)
            self.criterion = nn.CrossEntropyLoss()
            self.metric_name = "Accuracy"
        elif self.task == 'color':
            # Multi-label classification (Predicting multiple colors simultaneously)
            self.criterion = nn.BCEWithLogitsLoss()
            self.metric_name = "F1-Score"
        else:
            raise ValueError("Task must be either 'count' or 'color'")

        self.best_metric = 0.0

    def calculate_metric(self, logits, labels):
        """Calculates the correct metric based on the task type."""
        with torch.no_grad():
            if self.task == 'count':
                # Accuracy for counting
                preds = torch.argmax(logits, dim=1)
                correct = (preds == labels).sum().item()
                total = labels.size(0)
                return correct / total
            
            elif self.task == 'color':
                # F1 Score for colors
                preds = (torch.sigmoid(logits) > 0.5).cpu().numpy()
                labels_np = labels.cpu().numpy()
                # Use macro average for multi-label classification
                return f1_score(labels_np, preds, average='macro', zero_division=0)

    def train_epoch(self):
        self.model.train()
        # Ensure encoder stays in eval mode (prevents BatchNorm/Dropout from updating)
        self.model.encoder.eval() 
        
        total_loss = 0
        all_logits = []
        all_labels = []

        pbar = tqdm(self.train_loader, desc=f"Training {self.task.capitalize()}")
        for images, labels in pbar:
            images = images.to(self.device)
            # BCEWithLogits requires float labels, CrossEntropy requires long (integers)
            labels = labels.float().to(self.device) if self.task == 'color' else labels.long().to(self.device)

            self.optimizer.zero_grad()
            
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            all_logits.append(logits.detach())
            all_labels.append(labels.detach())
            
            pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        # Calculate epoch metric
        epoch_logits = torch.cat(all_logits, dim=0)
        epoch_labels = torch.cat(all_labels, dim=0)
        epoch_metric = self.calculate_metric(epoch_logits, epoch_labels)
        
        return total_loss / len(self.train_loader), epoch_metric

    def evaluate(self):
        self.model.eval()
        total_loss = 0
        all_logits = []
        all_labels = []

        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc=f"Evaluating {self.task.capitalize()}"):
                images = images.to(self.device)
                labels = labels.float().to(self.device) if self.task == 'color' else labels.long().to(self.device)

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                total_loss += loss.item()
                all_logits.append(logits.detach())
                all_labels.append(labels.detach())

        epoch_logits = torch.cat(all_logits, dim=0)
        epoch_labels = torch.cat(all_labels, dim=0)
        val_metric = self.calculate_metric(epoch_logits, epoch_labels)
        
        return total_loss / len(self.val_loader), val_metric

    def fit(self, model_name="clip"):
        print(f"--- Starting Linear Probing for {self.task.upper()} ({model_name}) ---")
        
        for epoch in range(self.epochs):
            train_loss, train_metric = self.train_epoch()
            val_loss, val_metric = self.evaluate()

            print(f"Epoch {epoch+1}/{self.epochs}")
            print(f"Train Loss: {train_loss:.4f} | Train {self.metric_name}: {train_metric:.4f}")
            print(f"Val Loss: {val_loss:.4f}   | Val {self.metric_name}: {val_metric:.4f}")

            # Save best model
            if val_metric > self.best_metric:
                self.best_metric = val_metric
                save_path = os.path.join(self.output_dir, f"best_probe_{model_name}_{self.task}.pth")
                
                # Only save the linear layer weights! (Saves disk space)
                torch.save(self.model.linear.state_dict(), save_path)
                print(f"--> Saved new best {model_name} probe for {self.task} (Val {self.metric_name}: {self.best_metric:.4f})")