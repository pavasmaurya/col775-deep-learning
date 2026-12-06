import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
import random


class BiLSTMEncoder(nn.Module):
    def __init__(self, vocab_sz, emb_sz, hid_sz, num_layers=1, dropout=0.1):
        super().__init__()

        self.layers = num_layers
        self.embed = nn.Embedding(vocab_sz, emb_sz)

        self.lstm = nn.LSTM(
            emb_sz,
            hid_sz,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.map_h = nn.Linear(hid_sz * 2, hid_sz)
        self.map_c = nn.Linear(hid_sz * 2, hid_sz)

    def forward(self, src):
        x = self.embed(src)
        enc_out, (h, c) = self.lstm(x)

        # last layer forward/backward
        h_f, h_b = h[-2], h[-1]
        c_f, c_b = c[-2], c[-1]

        h_cat = torch.cat([h_f, h_b], dim=1)
        c_cat = torch.cat([c_f, c_b], dim=1)

        h0 = torch.tanh(self.map_h(h_cat)).unsqueeze(0)
        c0 = torch.tanh(self.map_c(c_cat)).unsqueeze(0)

        if self.layers > 1:
            h0 = h0.repeat(self.layers, 1, 1)
            c0 = c0.repeat(self.layers, 1, 1)

        return enc_out, h0, c0


class LSTMDecoder(nn.Module):
    def __init__(self, vocab_sz, emb_sz, hid_sz, num_layers=1, use_attn=True, dropout=0.1):
        super().__init__()

        self.use_attn = use_attn
        self.hid = hid_sz

        self.embed = nn.Embedding(vocab_sz, emb_sz)

        in_dim = emb_sz + (hid_sz * 2) if use_attn else emb_sz

        self.lstm = nn.LSTM(
            in_dim,
            hid_sz,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        if self.use_attn:
            self.energy = nn.Linear(hid_sz * 3, hid_sz)
            self.score = nn.Linear(hid_sz, 1, bias=False)

        out_dim = hid_sz + (hid_sz * 2) + emb_sz if use_attn else hid_sz
        self.fc = nn.Linear(out_dim, vocab_sz)

    def forward(self, token, h, c, enc_out=None):
        emb = self.embed(token)

        if self.use_attn and enc_out is not None:
            seq_len = enc_out.size(1)

            h_last = h[-1].unsqueeze(1).expand(-1, seq_len, -1)

            energy = torch.tanh(self.energy(torch.cat([h_last, enc_out], dim=2)))
            attn = self.score(energy).squeeze(2)
            weights = F.softmax(attn, dim=1)

            ctx = torch.bmm(weights.unsqueeze(1), enc_out)
            lstm_in = torch.cat([emb, ctx], dim=2)
        else:
            ctx = None
            lstm_in = emb

        out, (h, c) = self.lstm(lstm_in, (h, c))

        if self.use_attn:
            logits_in = torch.cat([out, ctx, emb], dim=2)
        else:
            logits_in = out

        pred = self.fc(logits_in.squeeze(1))
        return pred, h, c


class BERTEncoder(nn.Module):
    def __init__(self, hid_sz, num_layers=1, fine_tune=False):
        super().__init__()

        self.bert = BertModel.from_pretrained('./local_bert')

        for p in self.bert.parameters():
            p.requires_grad = fine_tune

        self.layers = num_layers
        bert_dim = self.bert.config.hidden_size

        self.proj_seq = nn.Linear(bert_dim, hid_sz * 2)
        self.proj_h = nn.Linear(bert_dim, hid_sz)
        self.proj_c = nn.Linear(bert_dim, hid_sz)

    def forward(self, src, mask=None):
        out = self.bert(input_ids=src, attention_mask=mask)

        seq = out.last_hidden_state
        enc_out = self.proj_seq(seq)

        cls = seq[:, 0]
        h0 = torch.tanh(self.proj_h(cls)).unsqueeze(0)
        c0 = torch.tanh(self.proj_c(cls)).unsqueeze(0)

        if self.layers > 1:
            h0 = h0.repeat(self.layers, 1, 1)
            c0 = c0.repeat(self.layers, 1, 1)

        return enc_out, h0, c0


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device, vocab_sz):
        super().__init__()

        self.enc = encoder
        self.dec = decoder
        self.dev = device
        self.vocab = vocab_sz

    def forward(self, src, tgt, src_mask=None, teacher_ratio=0.0):
        bsz, tgt_len = tgt.size()

        out = torch.zeros(bsz, tgt_len, self.vocab, device=self.dev)

        if isinstance(self.enc, BERTEncoder):
            enc_out, h, c = self.enc(src, mask=src_mask)
        else:
            enc_out, h, c = self.enc(src)

        token = tgt[:, 0].unsqueeze(1)

        for t in range(1, tgt_len):
            pred, h, c = self.dec(token, h, c, enc_out)
            out[:, t] = pred

            use_gt = random.random() < teacher_ratio
            next_tok = tgt[:, t] if use_gt else pred.argmax(1)

            token = next_tok.unsqueeze(1)

        return out