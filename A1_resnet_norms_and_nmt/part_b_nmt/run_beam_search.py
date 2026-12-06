import torch
import pandas as pd
from transformers import PreTrainedTokenizerFast

from utils import evaluate_beam
from model import BERTEncoder, LSTMDecoder, Seq2Seq
from preprocess import get_loader


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading test data...")
    df = pd.read_csv("./data/Hindi_public_test.csv")

    src = df["source"].str.replace("translate to Hindi: ", "", regex=False).tolist()
    tgt = df["translated"].tolist()

    tok = PreTrainedTokenizerFast.from_pretrained("./tgt_tokenizer")

    loader = get_loader(src, tgt, tok, bs=1, use_bert=True)

    hid = 512
    vocab_sz = len(tok)

    enc = BERTEncoder(hid, num_layers=1, fine_tune=True)
    dec = LSTMDecoder(vocab_sz, emb_sz=256, hid_sz=hid, num_layers=1, use_attn=True)

    net = Seq2Seq(enc, dec, device, vocab_sz)

    print("Loading weights...")
    ckpt = torch.load("weights/Model4_FinetunedBERT_checkpoint.pth", map_location=device)
    net.load_state_dict(ckpt["model_state"])

    net = net.to(device)

    sos = tok.bos_token_id
    eos = tok.eos_token_id

    max_len = 50
    beams = [5, 10, 20]

    print("Running beam evaluation...")
    evaluate_beam(
        model=net,
        loader=loader,
        tokenizer=tok,
        sos=sos,
        eos=eos,
        max_len=max_len,
        beam_list=beams,
        device=device
    )


if __name__ == "__main__":
    main()