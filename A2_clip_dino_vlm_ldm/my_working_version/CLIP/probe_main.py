import os
import torch
import argparse
from model import ImageEncoder
from probe import LinearProbe
from probe_trainer import ProbeTrainer
from probe_dataset import create_probe_dataloaders

def parse_args():
    parser = argparse.ArgumentParser(description="Linear Probing on CLEVR")
    
    # Task specific arguments
    parser.add_argument("--task", type=str, choices=['count', 'color'], required=True, help="Task to evaluate")
    parser.add_argument("--use_gap", action="store_true", help="Use Global Average Pooling instead of CLS token")
    parser.add_argument("--weights_path", type=str, required=True, help="Path to your pre-trained model .pth file")
    
    # Dataset Paths
    base_dir = "./data/A2_dataset/Part_Aa"
    parser.add_argument("--train_img_dir", type=str, default=f"{base_dir}/Clevr_official/images/train")
    parser.add_argument("--val_img_dir", type=str, default=f"{base_dir}/Clevr_official/images/val")
    parser.add_argument("--probe_json_dir", type=str, default=f"{base_dir}/Probe-Datasets")
    
    # Output Path
    parser.add_argument("--output_dir", type=str, default="~/scratch/deep_learning/Assignment2/probe_checkpoints", help="Directory to save probe weights")
    
    # Training hyperparams
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ==========================================
    # PATH RESOLUTION: Expand '~' and get absolute paths
    # ==========================================
    train_img_dir = os.path.abspath(os.path.expanduser(args.train_img_dir))
    val_img_dir = os.path.abspath(os.path.expanduser(args.val_img_dir))
    probe_json_dir = os.path.abspath(os.path.expanduser(args.probe_json_dir))
    weights_path = os.path.abspath(os.path.expanduser(args.weights_path))
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"=== Setting up {args.task.upper()} Probing ===")
    
    # 1. Resolve JSON paths based on task
    json_task_name = "colors" if args.task == "color" else "count"
    
    train_json = os.path.join(probe_json_dir, f"clevr_{json_task_name}_train.json")
    val_json = os.path.join(probe_json_dir, f"clevr_{json_task_name}_val.json")
    
    # 2. Get DataLoaders
    train_loader, val_loader = create_probe_dataloaders(
        train_json, train_img_dir, val_json, val_img_dir, args.task, args.batch_size
    )
    
    # Determine number of classes for the linear layer
    num_classes = 11 if args.task == 'count' else 8
    
    # 3. Load the Pre-trained Vision Encoder
    print(f"Loading weights from: {weights_path}")
    vision_encoder = ImageEncoder()
    
    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    
    # === THE FIX: Use the exact key your trainer saved ===
    if 'image_encoder' in checkpoint:
        vision_encoder.load_state_dict(checkpoint['image_encoder'])
    elif 'image_model_state_dict' in checkpoint:  # Fallback just in case
        vision_encoder.load_state_dict(checkpoint['image_model_state_dict'])
    else:
        vision_encoder.load_state_dict(checkpoint)
        
    # 4. Wrap it in the Linear Probe
    probe_model = LinearProbe(
        pretrained_vision_encoder=vision_encoder, 
        embedding_dim=384, 
        num_classes=num_classes, 
        use_gap=args.use_gap
    )
    
    # 5. Train!
    trainer = ProbeTrainer(
        model=probe_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        task=args.task,
        output_dir=output_dir,
        lr=args.lr,
        epochs=args.epochs
    )
    
    trainer.fit(model_name="clip" + ("_gap" if args.use_gap else "_cls"))

if __name__ == "__main__":
    main()