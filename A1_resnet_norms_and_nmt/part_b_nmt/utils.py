import torch
import torch.nn.functional as F
import time
import sacrebleu


def _unwrap(model):
    return model.module if hasattr(model, "module") else model


def beam_decode(model, src, mask, sos, eos, max_len, k, device):
    model.eval()
    core = _unwrap(model)

    with torch.no_grad():
        if hasattr(core.encoder, "bert"):
            enc_out, h, c = core.encoder(src, attention_mask=mask)
        else:
            enc_out, h, c = core.encoder(src)

        beams = [(0.0, [sos], h, c)]

        for _ in range(max_len):
            pool = []

            for score, seq, h_i, c_i in beams:
                if seq[-1] == eos:
                    pool.append((score, seq, h_i, c_i))
                    continue

                inp = torch.tensor([[seq[-1]]], device=device)

                out, h_new, c_new = core.decoder(inp, h_i, c_i, enc_out)

                logp = F.log_softmax(out.squeeze(1), dim=1)
                vals, idxs = logp.topk(k)

                for j in range(k):
                    nxt = idxs[0, j].item()
                    sc = score + vals[0, j].item()

                    pool.append((
                        sc,
                        seq + [nxt],
                        h_new.clone(),
                        c_new.clone()
                    ))

            beams = sorted(pool, key=lambda x: x[0], reverse=True)[:k]

            if all(s[-1] == eos for _, s, _, _ in beams):
                break

        alpha = 0.7
        best = max(beams, key=lambda x: x[0] / (len(x[1]) ** alpha))[1]

        return best[1:]


def evaluate_beam(model, loader, tokenizer, sos, eos, max_len, beam_list, device):
    print(f"{'Beam':<8} | {'Time(ms)':<15} | {'BLEU':<8} | {'chrF':<8} | {'TER':<8}")
    print("-" * 60)

    assert loader.batch_size == 1

    for k in [1] + beam_list:
        preds, refs = [], []

        start = time.time()

        for src, tgt, mask in loader:
            src = src.to(device)
            tgt = tgt.to(device)
            mask = mask.to(device) if mask is not None else None

            seq = beam_decode(model, src, mask, sos, eos, max_len, k, device)

            pred_txt = tokenizer.decode(seq, skip_special_tokens=True)
            tgt_txt = tokenizer.decode(tgt[0].tolist(), skip_special_tokens=True)

            preds.append(pred_txt)
            refs.append(tgt_txt)

        elapsed = time.time() - start
        avg_ms = (elapsed / len(loader)) * 1000

        bleu = sacrebleu.corpus_bleu(preds, [refs]).score
        chrf = sacrebleu.corpus_chrf(preds, [refs]).score
        ter = sacrebleu.corpus_ter(preds, [refs]).score

        tag = "Greedy" if k == 1 else str(k)
        print(f"{tag:<8} | {avg_ms:<15.2f} | {bleu:<8.2f} | {chrf:<8.2f} | {ter:<8.2f}")


def compute_metrics(preds, refs):
    return {
        "BLEU": sacrebleu.corpus_bleu(preds, [refs]).score,
        "chrF": sacrebleu.corpus_chrf(preds, [refs]).score,
        "TER": sacrebleu.corpus_ter(preds, [refs]).score
    }