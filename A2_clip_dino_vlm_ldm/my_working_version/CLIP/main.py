import os
import torch
import argparse
from model import TextEncoder, ImageEncoder  
from preprocessing import create_dataloaders 
from trainer import CLIPTrainer              

def parse_args():
    parser = argparse.ArgumentParser(description="Train CLIP on CLEVR Dataset")
    
    # Dataset Paths
    base_dir = "./data/A2_dataset/Part_A"
    parser.add_argument("--train_img_dir", type=str, default=f"{base_dir}/train/images")
    parser.add_argument("--train_json", type=str, default=f"{base_dir}/train/clevr_train_captions.json")
    parser.add_argument("--val_img_dir", type=str, default=f"{base_dir}/val/images")
    parser.add_argument("--val_json", type=str, default=f"{base_dir}/val/clevr_val_captions.json")
    
    # Output Path
    parser.add_argument("--output_dir", type=str, default="~/scratch/deep_learning/Assignment2/clip_checkpoints", help="Directory to save model weights")
    
    # Hyperparameters
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=5e-4, help="Peak learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.2, help="Weight decay for AdamW")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Percentage of total steps for LR warmup")
    parser.add_argument("--max_seq_len", type=int, default=77, help="Maximum sequence length for tokenizer")

    return parser.parse_args()

def main():
    args = parse_args()
    
    # ==========================================
    # PATH RESOLUTION: Expand '~' and get absolute paths
    # ==========================================
    train_img_dir = os.path.abspath(os.path.expanduser(args.train_img_dir))
    train_json = os.path.abspath(os.path.expanduser(args.train_json))
    val_img_dir = os.path.abspath(os.path.expanduser(args.val_img_dir))
    val_json = os.path.abspath(os.path.expanduser(args.val_json))
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Environment Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"=== Starting CLIP Pre-training ===")
    print(f"Saving checkpoints to: {output_dir}")

    # 2. Data Loading
    print("\n[1/4] Preparing Data Loaders and Tokenizer...")
    train_loader, val_loader, tokenizer = create_dataloaders(
        train_img_dir=train_img_dir,
        train_json_path=train_json,
        val_img_dir=val_img_dir,
        val_json_path=val_json,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len
    )
    vocab_size = len(tokenizer)
    print(f"--> Vocabulary Size: {vocab_size}")

    # 3. Model Initialization
    print("\n[2/4] Initializing Vision and Text Encoders...")
    text_model = TextEncoder(vocab_size=vocab_size, max_seq_len=args.max_seq_len)
    image_model = ImageEncoder()

    # 4. Trainer Initialization
    print("\n[3/4] Initializing Trainer (Optimizer, Scaler, Scheduler)...")
    trainer = CLIPTrainer(
        text_model=text_model,
        image_model=image_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        output_dir=output_dir,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio
    )

    # 5. Execute Training Loop
    print("\n[4/4] Starting Training Loop...")
    trainer.fit()
    print("\n=== Training Complete ===")

if __name__ == "__main__":
    main()