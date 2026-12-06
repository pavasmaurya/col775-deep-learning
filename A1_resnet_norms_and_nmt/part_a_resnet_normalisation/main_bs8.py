import os
import sys
import json
import torch
import torch.nn as nn

from preprocessing import DataPipeline
from train import ResNetTrainer
from architecture import resnet18, CustomBatchNorm2d, CustomGroupNorm

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def main():
    if len(sys.argv) != 2:
        print("Usage: python script.py [BN | GN]")
        sys.exit(1)

    key = sys.argv[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"{key} (BS=8) on {device}")

    train_path = "./data/train"
    val_path = "./data/val"

    bs = 8
    epochs = 50

    os.makedirs("weights", exist_ok=True)
    os.makedirs("histories", exist_ok=True)

    dp = DataPipeline(train_path, val_path, batch_size=bs)
    train_loader, val_loader = dp.get_dataloaders(num_workers=8)

    norm_map = {
        "BN": CustomBatchNorm2d,
        "GN": CustomGroupNorm
    }

    if key not in norm_map:
        print(f"Invalid option: {key}")
        sys.exit(1)

    hist_file = f"histories/{key}_BS8_history.json"
    best_file = f"weights/{key}_BS8_best.pth"
    ckpt_file = f"weights/{key}_BS8_checkpoint.pth"

    if os.path.isfile(hist_file):
        print(f"{key} already completed")
        return

    net = resnet18(num_classes=100, norm_layer=norm_map[key])

    if torch.cuda.device_count() > 1:
        net = nn.DataParallel(net)
        print(f"Using {torch.cuda.device_count()} GPUs")

    trainer = ResNetTrainer(
        net,
        train_loader,
        val_loader,
        device,
        num_epochs=epochs
    )

    hist = trainer.fit(save_path=best_file, resume_path=ckpt_file)

    with open(hist_file, "w") as f:
        json.dump(hist, f)

    print(f"Done: {key} (BS=8)")


if __name__ == "__main__":
    main()