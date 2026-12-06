import torch
import torch.nn as nn
import torch.optim as optim

from architecture import resnet18, CustomBatchNorm2d, CustomGroupNorm, CustomBatchInstanceNorm2d


def run_single_batch_overfit():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("=" * 40)

    print("Loading ResNet18 with CustomBatchNorm2d")
    net = resnet18(num_classes=100, norm_layer=CustomBatchNorm2d).to(device)

    bs = 32
    data = torch.randn(bs, 3, 224, 224, device=device)
    labels = torch.randint(0, 100, (bs,), device=device)

    loss_fn = nn.CrossEntropyLoss()
    opt = optim.SGD(net.parameters(), lr=0.05, momentum=0.9)

    epochs = 50
    print("\nOverfitting on a single batch")
    print("-" * 40)

    net.train()
    for ep in range(epochs):
        opt.zero_grad()

        logits = net(data)
        loss_val = loss_fn(logits, labels)

        loss_val.backward()
        opt.step()

        preds = logits.argmax(dim=1)
        acc = (preds == labels).float().mean().item() * 100

        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"Epoch [{ep+1:02d}/{epochs}]  Loss: {loss_val.item():.4f}  Acc: {acc:.1f}%")

    print("=" * 40)

    if loss_val.item() < 0.1 and acc == 100.0:
        print("Overfit achieved")
    else:
        print("Did not fully overfit — inspect gradients or architecture")


if __name__ == "__main__":
    run_single_batch_overfit()