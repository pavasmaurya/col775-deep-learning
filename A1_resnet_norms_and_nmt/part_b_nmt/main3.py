import torch
import pandas as pd

from preprocess import get_loader
from model import BERTEncoder, LSTMDecoder, Seq2Seq
from train import SeqTrainer
from transformers import PreTrainedTokenizerFast


def load_data(path):
    df = pd.read_csv(path)

    src = df["source"].str.replace("translate to Hindi: ", "", regex=False).tolist()
    tgt = df["translated"].tolist()

    return src, tgt


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_src, train_tgt = load_data("./data/Hindi_train.csv")
    val_src, val_tgt = load_data("./data/Hindi_dev.csv")

    tok = PreTrainedTokenizerFast.from_pretrained("./tgt_tokenizer")

    train_loader = get_loader(train_src, train_tgt, tok, bs=16, use_bert=True)
    val_loader = get_loader(val_src, val_tgt, tok, bs=16, use_bert=True)

    hid = 512
    vocab_sz = len(tok)

    enc = BERTEncoder(hid, num_layers=1, fine_tune=False)
    dec = LSTMDecoder(vocab_sz, emb_sz=256, hid_sz=hid, num_layers=1, use_attn=True)

    net = Seq2Seq(enc, dec, device, vocab_sz).to(device)

    if torch.cuda.device_count() > 1:
        net = torch.nn.DataParallel(net)

    trainer = SeqTrainer(net, train_loader, val_loader, tok, device, lr=5e-4)

    trainer.fit(
        epochs=30,
        name="Model3_FrozenBERT",
        use_schedule=False,
        fixed_tf=0.6
    )


if __name__ == "__main__":
    main()