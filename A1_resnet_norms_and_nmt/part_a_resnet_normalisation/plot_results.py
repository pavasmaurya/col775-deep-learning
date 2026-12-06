import os
import json
import matplotlib.pyplot as plt


def main():
    os.makedirs("plots", exist_ok=True)

    if not os.path.isdir("histories"):
        print("No histories directory yet")
        return

    files = [f for f in os.listdir("histories") if f.endswith("_history.json")]
    if len(files) == 0:
        print("No history files found")
        return

    comp_fig = plt.figure(figsize=(12, 8))

    for fname in files:
        name = fname.replace("_history.json", "")
        path = os.path.join("histories", fname)

        with open(path, "r") as f:
            data = json.load(f)

        n = len(data["train_loss"])
        x = list(range(1, n + 1))

        # loss
        fig1 = plt.figure(figsize=(8, 6))
        plt.plot(x, data["train_loss"], label="train", linewidth=2)
        plt.plot(x, data["val_loss"], label="val", linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(name)
        plt.legend()
        plt.grid(alpha=0.6)
        plt.savefig(f"plots/{name}_loss.png", bbox_inches="tight")
        plt.close(fig1)

        # accuracy
        fig2 = plt.figure(figsize=(8, 6))
        plt.plot(x, data["train_acc"], label="train", linewidth=2)
        plt.plot(x, data["val_acc"], label="val", linewidth=2)
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title(name)
        plt.legend()
        plt.grid(alpha=0.6)
        plt.savefig(f"plots/{name}_acc.png", bbox_inches="tight")
        plt.close(fig2)

        plt.figure(comp_fig.number)
        plt.plot(x, data["val_acc"], label=name, linewidth=2)

    plt.figure(comp_fig.number)
    plt.xlabel("Epoch")
    plt.ylabel("Val Accuracy")
    plt.title("Comparison")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.grid(alpha=0.6)
    plt.tight_layout()
    plt.savefig("plots/val_accuracy_comparison.png")
    plt.close(comp_fig)

    print("Plots saved")


if __name__ == "__main__":
    main()