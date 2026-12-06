import os
import torch
import pandas as pd

from preprocess import build_bpe, build_src_vocab, get_loader
from model import BiLSTMEncoder, LSTMDecoder, Seq2Seq
from train import SeqTrainer
from transformers import PreTrainedTokenizerFast


def load_data(path):
    df = pd.read_csv(path)

    src = df["source"].str.replace("translate to Hindi: ", "", regex=False).tolist()
    tgt = df["translated"].tolist()

    return src, tgt


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{device}")

    train_src, train_tgt = load_data("./data/Hindi_train.csv")
    val_src, val_tgt = load_data("./data/Hindi_dev.csv")

    tok_dir = "./tgt_tokenizer"

    if not os.path.isdir(tok_dir):
        tok = build_bpe(train_tgt, save_path=tok_dir, vocab_size=5000)
    else:
        tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)

    vocab, emb_mat = build_src_vocab(
        train_src,
        glove_file="./glove.6B.100d.txt",
        max_size=10000
    )

    bs = 64
    train_loader = get_loader(train_src, train_tgt, tok, bs=bs, src_vocab=vocab, use_bert=False)
    val_loader = get_loader(val_src, val_tgt, tok, bs=bs, src_vocab=vocab, use_bert=False)

    emb_dim = 100
    hid = 512
    vocab_sz = len(tok)

    enc = BiLSTMEncoder(len(vocab), emb_dim, hid, num_layers=1, dropout=0.1)
    enc.embed.weight.data.copy_(emb_mat)

    dec = LSTMDecoder(vocab_sz, emb_sz=emb_dim, hid_sz=hid, num_layers=1, use_attn=False, dropout=0.1)

    net = Seq2Seq(enc, dec, device, vocab_sz).to(device)

    if torch.cuda.device_count() > 1:
        net = torch.nn.DataParallel(net)

    trainer = SeqTrainer(net, train_loader, val_loader, tok, device, lr=1e-3)

    trainer.fit(
        epochs=30,
        name="Model1_NoAttention",
        use_schedule=False,
        fixed_tf=0.6
    )


if __name__ == "__main__":
    main()