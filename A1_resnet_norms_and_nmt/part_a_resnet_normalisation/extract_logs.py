import os
import re
import json


def extract_metrics(model_key):
    stats = {
        'train_loss': {}, 'val_loss': {},
        'train_acc': {}, 'val_acc': {}
    }

    files = [
        f"logs/{model_key}_out_run1.log",
        f"logs/{model_key}_out.log"
    ]

    ep_re = re.compile(r'Epoch\s+(\d+)/\d+')
    tr_re = re.compile(r'Train Loss:\s*([\d.]+)\s*\|\s*Acc:\s*([\d.]+)')
    va_re = re.compile(r'Val\s+Loss:\s*([\d.]+)\s*\|\s*Acc:\s*([\d.]+)')

    for fp in files:
        if not os.path.isfile(fp):
            continue

        print(f"Reading {fp}")
        ep_id = None

        with open(fp, 'r') as handle:
            for line in handle:
                m_ep = ep_re.search(line)
                if m_ep:
                    ep_id = int(m_ep.group(1))
                    continue

                if ep_id is None:
                    continue

                m_tr = tr_re.search(line)
                if m_tr:
                    stats['train_loss'][ep_id] = float(m_tr.group(1))
                    stats['train_acc'][ep_id] = float(m_tr.group(2))
                    continue

                m_va = va_re.search(line)
                if m_va:
                    stats['val_loss'][ep_id] = float(m_va.group(1))
                    stats['val_acc'][ep_id] = float(m_va.group(2))

    # keep only epochs with both train + val present
    valid = sorted(
        ep for ep in stats['val_acc']
        if ep in stats['train_loss']
    )

    if len(valid) == 0:
        print(f"No usable logs for {model_key}")
        return

    merged = {
        'train_loss': [stats['train_loss'][e] for e in valid],
        'val_loss': [stats['val_loss'][e] for e in valid],
        'train_acc': [stats['train_acc'][e] for e in valid],
        'val_acc': [stats['val_acc'][e] for e in valid]
    }

    os.makedirs("histories", exist_ok=True)
    out_path = f"histories/{model_key}_history.json"

    with open(out_path, 'w') as f:
        json.dump(merged, f, indent=4)

    print(f"Saved {out_path} ({len(valid)} epochs)")


if __name__ == "__main__":
    model_list = ["Baseline", "BIN", "IN", "LN", "BN", "GN"]

    for name in model_list:
        extract_metrics(name)