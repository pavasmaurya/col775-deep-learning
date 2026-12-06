import os
import torch


def inspect_weights():
    path = "weights/Model4_FinetunedBERT_checkpoint.pth"

    if not os.path.isfile(path):
        print(f"Missing: {path}")
        return

    print(f"Checkpoint → {path}\n")

    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model_state", ckpt)

    print(f"{'Layer':<50} | Shape")
    print("-" * 70)

    dec_keys = []

    for k, v in state.items():
        if isinstance(v, torch.Tensor):
            shp = list(v.shape)
        else:
            shp = f"[{type(v).__name__}]"

        if isinstance(k, str) and "decoder" in k:
            print(f"\033[93m{k:<50} | {shp}\033[0m")
            dec_keys.append(k)
        else:
            print(f"{str(k):<50} | {shp}")

    print("\nSummary")
    print(f"Entries: {len(state)}")
    print("Check embedding / output layers manually.")


if __name__ == "__main__":
    inspect_weights()