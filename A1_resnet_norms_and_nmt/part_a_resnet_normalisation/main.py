import os
import json
import torch
import torch.nn as nn

from preprocessing import DataPipeline
from train import ResNetTrainer
from architecture import (
    resnet18,
    NoNorm,
    CustomBatchNorm2d,
    CustomInstanceNorm2d,
    CustomBatchInstanceNorm2d,
    CustomLayerNorm,
    CustomGroupNorm
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_root = "./data/train"
    val_root = "./data/val"

    bs = 128
    epochs = 100

    os.makedirs("weights", exist_ok=True)
    os.makedirs("histories", exist_ok=True)

    dp = DataPipeline(train_root, val_root, batch_size=bs)
    train_loader, val_loader = dp.get_dataloaders(num_workers=4)

    norm_map = {
        "Baseline": nn.BatchNorm2d,
        "NN": NoNorm,
        "BN": CustomBatchNorm2d,
        "IN": CustomInstanceNorm2d,
        "BIN": CustomBatchInstanceNorm2d,
        "LN": CustomLayerNorm,
        "GN": CustomGroupNorm
    }

    for key, norm_fn in norm_map.items():
        hist_file = f"histories/{key}_history.json"

        if os.path.isfile(hist_file):
            print(f"{key} skipped")
            continue

        print(f"\n[{key}]")

        net = resnet18(num_classes=100, norm_layer=norm_fn)

        trainer = ResNetTrainer(
            net,
            train_loader,
            val_loader,
            device,
            num_epochs=epochs
        )

        best_file = f"weights/{key}_best.pth"
        ckpt_file = f"weights/{key}_checkpoint.pth"

        hist = trainer.fit(save_path=best_file, resume_path=ckpt_file)

        with open(hist_file, "w") as f:
            json.dump(hist, f)

        print(f"{key} done")

    print("\nAll runs completed")


if __name__ == "__main__":
    main()