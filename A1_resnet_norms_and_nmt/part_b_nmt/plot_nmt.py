import os
import json
import matplotlib.pyplot as plt


def plot_metrics(name):
    path = f"histories/{name}_history.json"
    if not os.path.isfile(path):
        return

    with open(path, "r") as f:
        data = json.load(f)

    x = list(range(len(data["train_loss"])))

    # loss
    fig1 = plt.figure(figsize=(8, 5))
    plt.plot(x, data["train_loss"], label="train", linewidth=2)
    plt.plot(x, data["val_loss"], label="val", linewidth=2)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(name)
    plt.legend()
    plt.grid(alpha=0.6)
    plt.savefig(f"plots/{name}_loss.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # metrics
    fig2 = plt.figure(figsize=(8, 5))
    plt.plot(x, data["val_bleu"], label="BLEU", linewidth=2)
    plt.plot(x, data["val_chrf"], label="chrF", linewidth=2)
    plt.plot(x, data["val_ter"], label="TER", linestyle="--", linewidth=2)
    plt.xlabel("epoch")
    plt.ylabel("score")
    plt.title(name)
    plt.legend()
    plt.grid(alpha=0.6)
    plt.savefig(f"plots/{name}_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print(f"{name} plotted")


def plot_tf(name):
    path = f"histories/{name}_history.json"
    if not os.path.isfile(path):
        return

    with open(path, "r") as f:
        data = json.load(f)

    if "tf_ratio" not in data:
        return

    x = list(range(len(data["train_loss"])))

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(x, data["train_loss"], label="train", linewidth=2)
    ax1.plot(x, data["val_loss"], label="val", linewidth=2)
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.grid(alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(x, data["tf_ratio"], label="tf", linestyle=":", linewidth=3)
    ax2.set_ylabel("tf ratio")
    ax2.set_ylim(-0.05, 1.05)

    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2)

    os.makedirs("plots", exist_ok=True)
    plt.savefig(f"plots/{name}_tf.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"{name} tf plot")


if __name__ == "__main__":
    os.makedirs("plots", exist_ok=True)

    model_list = [
        "Model1_NoAttention",
        "Model2_Attention",
        "Model3_FrozenBERT",
        "Model4_FinetunedBERT",
        "Model_Marathi_Scratch",
        "Model_Marathi_Transfer"
    ]

    for m in model_list:
        plot_metrics(m)

        if m == "Model4_FinetunedBERT":
            plot_tf(m)