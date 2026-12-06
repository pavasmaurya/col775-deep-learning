import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from architecture import resnet18, CustomBatchNorm2d
from preprocessing import DataPipeline

try:
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    NEW_API = True
except ImportError:
    NEW_API = False


def _denorm(img_tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0, 1)


def _run_cam(model, inputs, labels, originals, class_map, device, out_file):
    model.eval()
    model.to(device)

    target_layers = [model.layer4[-1]]

    if NEW_API:
        cam_obj = GradCAM(model=model, target_layers=target_layers)
    else:
        cam_obj = GradCAM(
            model=model,
            target_layers=target_layers,
            use_cuda=(device.type == "cuda")
        )

    n = len(inputs)
    fig, ax = plt.subplots(n, 2, figsize=(10, 5 * n))
    if n == 1:
        ax = [ax]

    for idx in range(n):
        x = inputs[idx].unsqueeze(0).to(device)
        y_true = labels[idx]

        if torch.is_tensor(y_true):
            y_true = y_true.item()

        if NEW_API:
            cam_map = cam_obj(input_tensor=x, targets=[ClassifierOutputTarget(y_true)])[0]
        else:
            cam_map = cam_obj(input_tensor=x, target_category=y_true)[0]

        overlay = show_cam_on_image(originals[idx], cam_map, use_rgb=True)

        with torch.no_grad():
            pred = model(x).argmax(dim=1).item()

        status = "Correct" if pred == y_true else "Wrong"

        ax[idx][0].imshow(originals[idx])
        ax[idx][0].set_title(f"True: {class_map.get(y_true, y_true)}")
        ax[idx][0].axis("off")

        ax[idx][1].imshow(overlay)
        ax[idx][1].set_title(f"{status} | Pred: {class_map.get(pred, pred)}")
        ax[idx][1].axis("off")

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_file}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GradCAM on {device}")

    net = resnet18(num_classes=100, norm_layer=CustomBatchNorm2d)
    ckpt = torch.load("weights/BN_BS8_best.pth", map_location=device)

    state = ckpt.get("model_state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    net.load_state_dict(state)

    dp = DataPipeline("./data/train", "./data/val", batch_size=1)
    _, val_loader = dp.get_dataloaders(num_workers=4)

    class_map = {i: f"Class {i}" for i in range(100)}

    targets = [0, 10, 20, 30, 40]
    bucket = {c: {"ok": [], "bad": []} for c in targets}

    net.to(device).eval()

    with torch.no_grad():
        for x, y in val_loader:
            cls = y[0].item()
            if cls not in bucket:
                continue

            if len(bucket[cls]["ok"]) >= 5 and len(bucket[cls]["bad"]) >= 5:
                continue

            x = x.to(device)
            pred = net(x).argmax(dim=1).item()

            img = _denorm(x[0])
            sample = (x[0].cpu(), cls, img)

            if pred == cls and len(bucket[cls]["ok"]) < 5:
                bucket[cls]["ok"].append(sample)
            elif pred != cls and len(bucket[cls]["bad"]) < 5:
                bucket[cls]["bad"].append(sample)

            if all(len(v["ok"]) == 5 and len(v["bad"]) == 5 for v in bucket.values()):
                break

    os.makedirs("plots/gradcam", exist_ok=True)

    for cls in targets:
        samples = bucket[cls]["ok"] + bucket[cls]["bad"]
        if not samples:
            continue

        inputs = [s[0] for s in samples]
        labels = [s[1] for s in samples]
        originals = [s[2] for s in samples]

        save_path = f"plots/gradcam/Class_{cls}_GradCAM.png"
        print(f"Class {cls}")
        _run_cam(net, inputs, labels, originals, class_map, device, save_path)


if __name__ == "__main__":
    main()