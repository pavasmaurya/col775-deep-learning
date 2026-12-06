import os
import json
import matplotlib.pyplot as plt


def plot_training_curves(name):
    path = f"histories/{name}_history.json"

    if not os.path.isfile(path):
        print(f"Missing: {path}")
        return

    with open(path, "r") as f:
        data = json.load(f)

    n = len(data["train_loss"])
    x = list(range(n))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax_loss, ax_acc = axes

    # loss
    ax_loss.plot(x, data["train_loss"], label="train", linewidth=2)
    ax_loss.plot(x, data["val_loss"], label="val", linewidth=2)
    ax_loss.set_title(f"{name} loss")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.6)

    # accuracy
    ax_acc.plot(x, data["train_acc"], label="train", linewidth=2)
    ax_acc.plot(x, data["val_acc"], label="val", linewidth=2)
    ax_acc.set_title(f"{name} score")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("value")
    ax_acc.legend()
    ax_acc.grid(alpha=0.6)

    plt.tight_layout()

    os.makedirs("plots", exist_ok=True)
    out = f"plots/{name}_curves.png"
    plt.savefig(out, dpi=300)
    plt.close(fig)

    print(f"Saved {out}")


if __name__ == "__main__":
    model_list = [
        "Baseline", "NN", "BN", "IN",
        "BIN", "LN", "GN", "BN_BS8", "GN_BS8"
    ]

    for m in model_list:
        plot_training_curves(m)