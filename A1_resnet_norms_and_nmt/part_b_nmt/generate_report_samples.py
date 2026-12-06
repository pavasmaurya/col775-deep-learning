import torch
import pandas as pd

from transformers import AutoTokenizer, PreTrainedTokenizerFast

from model import BERTEncoder, BiLSTMEncoder, LSTMDecoder, Seq2Seq
from utils import beam_decode
from preprocess import build_src_vocab


def _clean_state(state):
    return {
        k.replace("module.", "") if k.startswith("module.") else k: v
        for k, v in state.items()
    }


def load_bert(path, vocab_sz, device, tune=True):
    hid = 512

    enc = BERTEncoder(hid, num_layers=1, fine_tune=tune)
    dec = LSTMDecoder(vocab_sz, emb_sz=256, hid_sz=hid, num_layers=1, use_attn=True)

    net = Seq2Seq(enc, dec, device, vocab_sz)

    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model_state", ckpt)

    net.load_state_dict(_clean_state(state))
    return net.to(device).eval()


def load_glove(path, src_sz, tgt_sz, device, attn):
    hid = 512

    enc = BiLSTMEncoder(src_sz, emb_sz=100, hid_sz=hid, num_layers=1)
    dec = LSTMDecoder(tgt_sz, emb_sz=100, hid_sz=hid, num_layers=1, use_attn=attn)

    net = Seq2Seq(enc, dec, device, tgt_sz)

    ckpt = torch.load(path, map_location=device)
    state = ckpt.get("model_state", ckpt)

    net.load_state_dict(_clean_state(state))
    return net.to(device).eval()


def infer_bert(net, text, src_tok, tgt_tok, device, beam=1):
    ids = src_tok.encode(text, add_special_tokens=True)
    x = torch.tensor(ids).unsqueeze(0).to(device)

    mask = (x != src_tok.pad_token_id).long()

    seq = beam_decode(
        net,
        x,
        mask,
        tgt_tok.bos_token_id,
        tgt_tok.eos_token_id,
        max_len=50,
        k=beam,
        device=device
    )

    return tgt_tok.decode(seq, skip_special_tokens=True)


def infer_glove(net, text, vocab, tgt_tok, device, beam=1):
    words = text.lower().split()
    unk = vocab.get("<unk>", 1)

    ids = [vocab.get(w, unk) for w in words]
    ids = [vocab.get("<sos>", 2)] + ids + [vocab.get("<eos>", 3)]

    x = torch.tensor(ids).unsqueeze(0).to(device)

    seq = beam_decode(
        net,
        x,
        None,
        tgt_tok.bos_token_id,
        tgt_tok.eos_token_id,
        max_len=50,
        k=beam,
        device=device
    )

    return tgt_tok.decode(seq, skip_special_tokens=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    src_tok = AutoTokenizer.from_pretrained("./local_bert")

    tok_hi = PreTrainedTokenizerFast.from_pretrained("./tgt_tokenizer")
    tok_mr_s = PreTrainedTokenizerFast.from_pretrained("./marathi_tokenizer_scratch")
    tok_mr_t = PreTrainedTokenizerFast.from_pretrained("./marathi_tokenizer")

    df_hi = pd.read_csv("./data/Hindi_public_test.csv")
    hi_src = df_hi["source"].str.replace("translate to Hindi: ", "", regex=False).tolist()
    hi_tgt = df_hi["translated"].tolist()

    df_mr = pd.read_csv("./data/Marathi_public_test.csv")
    mr_src = df_mr["source"].str.replace("translate to Marathi: ", "", regex=False).tolist()
    mr_tgt = df_mr["translated"].tolist()

    df_train = pd.read_csv("./data/Hindi_train.csv")
    train_src = df_train["source"].str.replace("translate to Hindi: ", "", regex=False).tolist()

    vocab, _ = build_src_vocab(train_src, glove_file="glove.6B.100d.txt", max_size=10000)

    m1 = load_glove("weights/Model1_NoAttention_checkpoint.pth", len(vocab), len(tok_hi), device, attn=False)
    m2 = load_glove("weights/Model2_Attention_checkpoint.pth", len(vocab), len(tok_hi), device, attn=True)

    m3 = load_bert("weights/Model3_FrozenBERT_checkpoint.pth", len(tok_hi), device, tune=False)
    m4 = load_bert("weights/Model4_FinetunedBERT_checkpoint.pth", len(tok_hi), device, tune=True)

    mr_s = load_bert("weights/Model_Marathi_Scratch_checkpoint.pth", len(tok_mr_s), device, tune=True)
    mr_t = load_bert("weights/Model_Marathi_Transfer_checkpoint.pth", len(tok_mr_t), device, tune=True)

    idxs = [5, 25, 50]

    print("\nHindi Comparison\n" + "-" * 60)
    for i in idxs:
        eng = hi_src[i]

        print(f"\nInput: {eng}")
        print(f"GT   : {hi_tgt[i]}")

        print("M1:", infer_glove(m1, eng, vocab, tok_hi, device))
        print("M2:", infer_glove(m2, eng, vocab, tok_hi, device))
        print("M3:", infer_bert(m3, eng, src_tok, tok_hi, device))
        print("M4:", infer_bert(m4, eng, src_tok, tok_hi, device))
        print("M4 beam:", infer_bert(m4, eng, src_tok, tok_hi, device, beam=5))

    print("\nMarathi Comparison\n" + "-" * 60)
    for i in idxs:
        eng = mr_src[i]

        print(f"\nInput: {eng}")
        print(f"GT   : {mr_tgt[i]}")

        print("Scratch :", infer_bert(mr_s, eng, src_tok, tok_mr_s, device))
        print("Transfer:", infer_bert(mr_t, eng, src_tok, tok_mr_t, device))


if __name__ == "__main__":
    main()