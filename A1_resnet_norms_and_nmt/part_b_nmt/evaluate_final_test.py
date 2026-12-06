import torch
import pandas as pd

from transformers import PreTrainedTokenizerFast

from utils import evaluate_beam
from model import BERTEncoder, LSTMDecoder, Seq2Seq
from preprocess import get_loader


def eval_model(name, tune, tok_dir, csv_path, device):
    print(f"\n{name}")

    df = pd.read_csv(csv_path)

    src = df["source"].tolist()
    if "Hindi" in csv_path:
        src = [str(s).replace("translate to Hindi: ", "") for s in src]

    tgt = df["translated"].tolist()

    tok = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    loader = get_loader(src, tgt, tok, bs=1, use_bert=True)

    hid = 512
    vocab_sz = len(tok)

    enc = BERTEncoder(hid, num_layers=1, fine_tune=tune)
    dec = LSTMDecoder(vocab_sz, emb_sz=256, hid_sz=hid, num_layers=1, use_attn=True)

    net = Seq2Seq(enc, dec, device, vocab_sz)

    ckpt = torch.load(f"weights/{name}_checkpoint.pth", map_location=device)
    net.load_state_dict(ckpt["model_state"])

    net = net.to(device)

    evaluate_beam(
        model=net,
        loader=loader,
        tokenizer=tok,
        sos=tok.bos_token_id,
        eos=tok.eos_token_id,
        max_len=50,
        beam_list=[],
        device=device
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    eval_model(
        "Model4_FinetunedBERT",
        tune=True,
        tok_dir="./tgt_tokenizer",
        csv_path="./data/Hindi_public_test.csv",
        device=device
    )

    eval_model(
        "Model_Marathi_Scratch",
        tune=True,
        tok_dir="./marathi_tokenizer_scratch",
        csv_path="./data/Marathi_public_test.csv",
        device=device
    )

    eval_model(
        "Model_Marathi_Transfer",
        tune=True,
        tok_dir="./marathi_tokenizer",
        csv_path="./data/Marathi_public_test.csv",
        device=device
    )


if __name__ == "__main__":
    main()