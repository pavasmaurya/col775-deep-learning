import os
import torch
import numpy as np
from collections import Counter
from torch.utils.data import Dataset, DataLoader

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

from transformers import PreTrainedTokenizerFast, AutoTokenizer


def build_bpe(texts, save_path="tgt_tokenizer", vocab_size=5000):
    print(f"BPE vocab={vocab_size}")

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<unk>", "<sos>", "<eos>"]
    )

    tok.train_from_iterator(texts, trainer)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<sos>",
        eos_token="<eos>"
    )

    os.makedirs(save_path, exist_ok=True)
    fast.save_pretrained(save_path)

    return fast


def build_src_vocab(texts, glove_file="glove.6B.100d.txt", max_size=10000):
    print("src vocab")

    counts = Counter()
    for t in texts:
        counts.update(str(t).lower().split())

    vocab = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}

    for w, _ in counts.most_common(max_size - 4):
        vocab[w] = len(vocab)

    print("loading glove")

    glove = {}
    with open(glove_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            glove[parts[0]] = np.asarray(parts[1:], dtype="float32")

    dim = 100
    mat = torch.zeros(len(vocab), dim)

    hit = 0
    for w, idx in vocab.items():
        vec = glove.get(w)
        if vec is not None:
            mat[idx] = torch.tensor(vec)
            hit += 1
        elif idx != 0:
            mat[idx] = torch.randn(dim) * 0.1

    print(f"{hit}/{len(vocab)} covered")

    return vocab, mat


class TranslationDataset(Dataset):
    def __init__(self, src, tgt, tgt_tok, src_vocab=None, use_bert=False):
        self.src = src
        self.tgt = tgt
        self.tgt_tok = tgt_tok
        self.use_bert = use_bert

        if use_bert:
            self.src_tok = AutoTokenizer.from_pretrained("./local_bert")
        else:
            self.vocab = src_vocab

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        s = str(self.src[i])
        t = str(self.tgt[i])

        tgt_ids = (
            [self.tgt_tok.bos_token_id] +
            self.tgt_tok.encode(t, add_special_tokens=False) +
            [self.tgt_tok.eos_token_id]
        )

        if self.use_bert:
            src_ids = self.src_tok.encode(s, add_special_tokens=True)
        else:
            words = s.lower().split()
            unk = self.vocab["<unk>"]

            src_ids = [self.vocab.get(w, unk) for w in words]
            src_ids = [self.vocab["<sos>"]] + src_ids + [self.vocab["<eos>"]]

        return torch.tensor(src_ids), torch.tensor(tgt_ids)


def pad_batch(batch, src_pad, tgt_pad):
    src, tgt = zip(*batch)

    src_pad = torch.nn.utils.rnn.pad_sequence(src, batch_first=True, padding_value=src_pad)
    tgt_pad = torch.nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=tgt_pad)

    mask = (src_pad != src_pad.new_tensor(src_pad[0][0])).long()
    return src_pad, tgt_pad, mask


def get_loader(src, tgt, tgt_tok, bs=64, src_vocab=None, use_bert=False):
    ds = TranslationDataset(src, tgt, tgt_tok, src_vocab, use_bert)

    src_pad = 0 if use_bert else src_vocab["<pad>"]
    tgt_pad = tgt_tok.pad_token_id

    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=lambda b: pad_batch(b, src_pad, tgt_pad)
    )