# COL775 Deep Learning (IIT Delhi, 2026)

## A1 — ResNet normalisation study & neural machine translation → [`A1_resnet_norms_and_nmt/`](A1_resnet_norms_and_nmt)
**Part 1.** ResNet-18 from scratch on ImageNet-100 with **from-scratch BatchNorm, InstanceNorm, Batch-Instance Norm, LayerNorm, GroupNorm** and a no-norm variant;
batch-size ablation and Grad-CAM. Trained on the IITD HPC cluster (PBS).

| Variant | Acc (%) | Macro-F1 |
|---|---|---|
| torch BN baseline | 79.78 | 79.74 |
| Custom BN | 79.04 | 78.94 |
| **Custom BN, batch 8** | **80.68** | **80.53** |
| GN | 78.20 | 78.04 |
| BIN | 78.16 | 78.05 |
| IN | 77.78 | 77.69 |
| LN | 76.00 | 75.83 |
| No normalisation | 75.28 | 75.17 |

**Part 2.** English→Hindi LSTM encoder-decoder: no attention → Bahdanau attention → frozen BERT encoder → fine-tuned BERT encoder
(best val BLEU 17.08, chrF 35.85; beam search peak 17.26). English→Marathi from scratch vs transfer from the Hindi model (val BLEU 23.74 vs **26.80**).

## A2 — CLIP, DINO, a small VLM and latent diffusion on CLEVR → [`A2_clip_dino_vlm_ldm/`](A2_clip_dino_vlm_ldm)
Team assignment with Yashwardhan Singh (`my_working_version/` is my own development copy).
- **Part A:** CLIP and DINO trained from scratch; CLIP retrieval **I→T R@1 96.21%, T→I R@1 96.39%**; linear probes and t-SNE.
- **Part B:** frozen DINO ViT + projector + frozen 4B LLM captioner → BLEU-4 ≈ 28.8.
- **Part C:** VAE (reconstruction FID 3.01) + text-conditioned latent diffusion; generation FID 70 → **10.75** via CFG tuning and an inference-time fix.

Reports are in each folder. Datasets (ImageNet-100, CLEVR, NMT corpora) and checkpoints are not included.
