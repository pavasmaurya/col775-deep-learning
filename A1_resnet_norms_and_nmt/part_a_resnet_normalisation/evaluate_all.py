import os
import torch
import torch.nn as nn
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import DataPipeline
from architecture import (
    resnet18, NoNorm, CustomBatchNorm2d, CustomInstanceNorm2d,
    CustomBatchInstanceNorm2d, CustomLayerNorm, CustomGroupNorm
)


def evaluate_model(name, norm_fn, device, loader):
    path = f"weights/{name}_best.pth"
    print(f"Evaluating {name}")

    if not os.path.isfile(path):
        print(f"  missing weights: {path}")
        return None

    net = resnet18(num_classes=100, norm_layer=norm_fn)

    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)

    cleaned = {
        k.replace("module.", "") if k.startswith("module.") else k: v
        for k, v in state.items()
    }

    net.load_state_dict(cleaned)
    net.to(device).eval()

    preds_all, targets_all = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            out = net(x)
            pred = out.argmax(dim=1)

            preds_all.extend(pred.cpu().numpy())
            targets_all.extend(y.cpu().numpy())

    acc = accuracy_score(targets_all, preds_all) * 100
    micro = f1_score(targets_all, preds_all, average='micro') * 100
    macro = f1_score(targets_all, preds_all, average='macro') * 100

    print(f"  Acc: {acc:.2f}% | Micro: {micro:.2f}% | Macro: {macro:.2f}%")

    return {
        "Model": name,
        "Accuracy": acc,
        "Micro-F1": micro,
        "Macro-F1": macro
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dp = DataPipeline("./data/train", "./data/val", batch_size=128)
    _, val_loader = dp.get_dataloaders(num_workers=4)

    model_map = {
        "Baseline": nn.BatchNorm2d,
        "NN": NoNorm,
        "BN": CustomBatchNorm2d,
        "IN": CustomInstanceNorm2d,
        "BIN": CustomBatchInstanceNorm2d,
        "LN": CustomLayerNorm,
        "GN": CustomGroupNorm,
        "BN_BS8": CustomBatchNorm2d,
        "GN_BS8": CustomGroupNorm
    }

    outputs = []
    os.makedirs("results", exist_ok=True)

    for key, norm in model_map.items():
        res = evaluate_model(key, norm, device, val_loader)
        if res is not None:
            outputs.append(res)

    table = pd.DataFrame(outputs)
    save_file = "results/final_metrics.csv"
    table.to_csv(save_file, index=False)

    print("\n" + "=" * 40)
    print("RESULTS")
    print("=" * 40)
    print(table.to_string(index=False))
    print(f"\nSaved → {save_file}")


if __name__ == "__main__":
    main()