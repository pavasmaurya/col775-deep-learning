import torch
import pandas as pd

from preprocess import build_bpe, get_loader
from model import BERTEncoder, LSTMDecoder, Seq2Seq
from train import SeqTrainer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{device}")

    train_df = pd.read_csv("data/Marathi_train.csv")
    val_df = pd.read_csv("data/Marathi_dev.csv")

    train_src = train_df["source"].tolist()
    train_tgt = train_df["translated"].tolist()
    val_src = val_df["source"].tolist()
    val_tgt = val_df["translated"].tolist()

    tok = build_bpe(train_tgt, save_path="marathi_tokenizer", vocab_size=10000)

    train_loader = get_loader(train_src, train_tgt, tok, bs=16, use_bert=True)
    val_loader = get_loader(val_src, val_tgt, tok, bs=16, use_bert=True)

    hid = 512
    emb_dim = 256
    vocab_sz = len(tok)

    enc = BERTEncoder(hid, num_layers=1, fine_tune=True)
    dec = LSTMDecoder(vocab_sz, emb_sz=emb_dim, hid_sz=hid, num_layers=1, use_attn=True)

    net = Seq2Seq(enc, dec, device, vocab_sz).to(device)

    ckpt_path = "weights/Model4_FinetunedBERT_checkpoint.pth"
    print(f"Loading: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["model_state"]

    filtered = {
        k: v for k, v in state.items()
        if "decoder.embedding" not in k and "decoder.fc" not in k
    }

    missing, unexpected = net.load_state_dict(filtered, strict=False)

    print(f"Loaded: {len(filtered)} layers")
    print(f"Reinitialized: {missing}")

    trainer = SeqTrainer(
        net,
        train_loader,
        val_loader,
        tok,
        device,
        lr=5e-5
    )

    trainer.fit(
        epochs=30,
        name="Model_Marathi_Transfer",
        use_schedule=True,
        fixed_tf=0.6
    )


if __name__ == "__main__":
    main()