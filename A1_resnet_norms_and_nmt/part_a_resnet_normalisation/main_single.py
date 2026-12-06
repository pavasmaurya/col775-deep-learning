import os
import sys
import json
import torch
import torch.nn as nn

from preprocessing import DataPipeline
from train import ResNetTrainer
from architecture import (
    resnet18, NoNorm, CustomBatchNorm2d, CustomInstanceNorm2d,
    CustomBatchInstanceNorm2d, CustomLayerNorm, CustomGroupNorm
)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


def main():
    if len(sys.argv) != 2:
        print("Usage: python script.py <variant>")
        sys.exit(1)

    key = sys.argv[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"{key} on {device}")

    train_root = "./data/train"
    val_root = "./data/val"

    bs = 128
    epochs = 100

    os.makedirs("weights", exist_ok=True)
    os.makedirs("histories", exist_ok=True)

    dp = DataPipeline(train_root, val_root, batch_size=bs)
    train_loader, val_loader = dp.get_dataloaders(num_workers=8)

    norm_map = {
        "Baseline": nn.BatchNorm2d,
        "NN": NoNorm,
        "BN": CustomBatchNorm2d,
        "IN": CustomInstanceNorm2d,
        "BIN": CustomBatchInstanceNorm2d,
        "LN": CustomLayerNorm,
        "GN": CustomGroupNorm
    }

    if key not in norm_map:
        print(f"Invalid variant: {key}")
        sys.exit(1)

    hist_file = f"histories/{key}_history.json"
    if os.path.isfile(hist_file):
        print(f"{key} already done")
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

    best_path = f"weights/{key}_best.pth"
    ckpt_path = f"weights/{key}_checkpoint.pth"

    hist = trainer.fit(save_path=best_path, resume_path=ckpt_path)

    with open(hist_file, "w") as f:
        json.dump(hist, f)

    print(f"Done: {key}")


if __name__ == "__main__":
    main()