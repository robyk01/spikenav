# SpikeNav — Experiment Log

> **Rule:** Every model must pass the **1-Batch Overfit Gate** locally on M3 before launching full runs on Kaggle.

## 1. Benchmark Configuration (Lock Early & Keep Fixed)
- **Dataset:** AI4Mars (Curiosity / Spirit / Opportunity)
- **Input Resolution:** *1024x1024, Greyscale, resized to 512x512*
- **Classes (4):** `0: Soil`, `1: Bedrock`, `2: Sand`, `3: Big Rock` (`255: Ignore / Unlabeled`)
- **Train / Val / Test Split:** *80/20 on labeled train rows*
- **Loss Function:** *CrossEntropy + Soft Dice (ignore_index=255)*
- **Safety Metric (`Hazard-Miss %`):** *Fraction of ground-truth hazard pixels (`Sand` or `Big Rock`) misclassified as safe (`Soil` or `Bedrock`)*

---

## 2. Main Comparison Table

| Run ID | Model | Family | Timesteps ($T$) | Params (M) | FLOPs / SOPs (G) | Est. Energy (mJ) | mIoU (%) | Hazard-Miss (%) | Soil | Bedrock | Sand | Big Rock | Avg Firing Rate | Notes / Checkpoint |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `E00` | Custom U-Net (dev) | CNN | — | 1.94 | — | — | 54.45 | 7.96 | 74.05 | 70.92 | 72.85 | 0.00 | N/A | Local M3 1-shard (824 train / 207 val), 5 ep, plain CE (`best_unet.pt`) |
| `E00b` | Custom U-Net (dev) | CNN | — | 1.94 | — | — | 57.51 | 8.90 | 78.53 | 71.58 | 79.95 | 0.00 | N/A | Local M3 1-shard, 5 ep, `0.5 CE + 0.5 SoftDice` (`best_unet.pt`) |
| `E01` | Custom U-Net | CNN | — | 1.94 | 12.07 MAC | 55.51 | 76.50 | 3.69 | 95.72 | 88.47 | 89.55 | 32.26 | N/A | Colab Pro L4, 13 shards, best ep 12/16 (Val mIoU 75.73%), `0.5 CE + 0.5 SoftDice` (`e01_best_unet.pt`) |
| `E01b` | U-Net (`256x256`) | CNN | — | 1.94 | ~3.02 MAC (est.) | ~13.88 (est.) | 79.03 | 4.04 | 97.43 | 92.48 | 93.74 | 32.45 | N/A | Colab L4, 13 shards, `img_size=256`, `16 ep`, `0.5 CE + 0.5 SoftDice` (Test Loss `0.1699`; 1/4 spatial MACs of `E01` pending `eval_energy.py` check) |
| `E02` | SegFormer-B0 | ViT | — | 3.72 | 7.78 MAC | 35.77 | 82.81 | 2.46 | 98.63 | 94.21 | 97.34 | 41.08 | N/A | Colab Pro L4, 13 shards, best ep 14/15 (Val mIoU 87.46%), `bs=16`, `lr=6e-5` + CosineAnnealingLR, ImageNet-pretrained `nvidia/mit-b0` (`checkpoints/best_segformer.pt`; prior `lr=1e-4` 12 ep run: 81.11% mIoU / 3.48% HM) |
| `E03` | Spiking U-Net | SNN | 1 | 1.94 | 2.45 MAC + 1.69 SOP | 12.81 | 63.13 | 12.00 | 85.74 | 72.60 | 82.07 | 12.11 | 16.77% | Colab A100, 13 shards, best ep 11/12 (Val mIoU 54.75%), `bs=16`, `lr=1e-3`, `0.5 CE + 0.5 SoftDice` (`best_spiking_unet_T1.pt`; idealized all-SOP upsample: 3.87 mJ) |
| `E03b` | Spiking U-Net (GN) | SNN | 1 | 1.94 | 2.45 MAC + 1.64 SOP | 12.76 | 57.18 | 20.51 | 82.37 | 74.60 | 71.76 | 0.00 | 15.97% | `GroupNorm(8)` ablation (`best_spiking-unet_T1_2.pt`), evaluated on local MPS FP32 (`T=1` BN under same MPS FP32 eval: 63.08% mIoU / 12.90% HM / 12.56% Big Rock) |
| `E04` | Spiking U-Net | SNN | 2 | 1.94 | 4.87 MAC + 3.99 SOP | 25.99 | 67.07 | 13.39 | 90.14 | 77.08 | 82.73 | 18.33 | 20.07% | Colab A100, 13 shards, `GroupNorm(8)`, best ep 12/12 (Val mIoU 59.63%), `bs=16`, `lr=1e-3` (`best_spiking-unet_T2.pt`; +19.69% over naive BN's 47.38%; idealized all-SOP upsample: 8.11 mJ) |
| `E05` | Spiking U-Net | SNN | 4 | 1.94 | 9.70 MAC + 9.32 SOP | 53.02 | 67.85 | 7.45 | 89.66 | 80.13 | 87.20 | 14.41 | 23.12% | Colab A100, 13 shards, `GroupNorm(8)`, best ep 12/12 (Val mIoU 63.82%), `bs=16`, `lr=1e-3` (`best_spiking-unet_T4.pt`; +10.26% over naive BN's 57.59%; idealized all-SOP upsample: 17.26 mJ) |
| `E05b` | Spiking U-Net (`256x256`) | SNN | 4 | 1.94 | 2.425 MAC + 2.320 SOP | 13.24 | 67.00 | 15.47 | 86.18 | 80.05 | 76.30 | 25.47 | 22.82% | Colab L4, 13 shards, `img_size=256`, `GroupNorm(8)`, `16 ep`, `bs=16`, `lr=1e-3` (Test Loss `0.3157`; `best_spiking_unet_256_T4_gn.pt`) |
| `E05c` | Spiking U-Net (Full-SOP) | SNN | 4 | 1.94 | 0.038 MAC + 9.624 SOP | 8.84 | 61.60 | 13.04 | 89.46 | 76.77 | 80.17 | 0.00 | 19.42% | Colab L4, 13 shards, `GroupNorm(8)`, `full_sop=True`, `12 ep` (resumed ep 6–12), `bs=8`, `lr=1e-3` (Val mIoU `57.94%`, Test Loss `0.3367`; `best_spiking_unet_512_T4_gn_fullsop.pt`) |
| `E06` | Spiking U-Net | SNN | 8 | 1.94 | 19.37 MAC + 17.04 SOP | 104.41 | 61.50 | 20.40 | 83.61 | 82.92 | 70.23 | 9.23 | 21.32% | Colab A100, 13 shards, `GroupNorm(8)`, best ep 12/12 (Val mIoU 57.79%), `bs=8`, `lr=1e-3` (`best_spiking-unet_T8.pt`; slower BPTT convergence under fixed 12 ep; idealized all-SOP upsample: 32.90 mJ) |
| `E07` | Spiking ResEnc U-Net | SNN | 4 | 3.36 | 0.042 MAC + 12.714 SOP | 11.64 | 70.49 | 9.35 | 89.09 | 84.66 | 81.33 | 26.89 | 21.12% | Colab L4, 13 shards, `GroupNorm(8)`, Full-SOP (`Upsample` + single Conv), `12 ep`, `lr=1e-3` (Val mIoU `67.93%`, Test Loss `0.3009`; `checkpoints/snn/res enc/best_spiking_resenc_unet_512_T4_gn_.pt`) |
| `E08` | ResEnc U-Net | CNN | — | 3.36 | 15.292 MAC | 70.35 | 78.62 | 3.14 | 96.54 | 92.63 | 94.19 | 31.13 | N/A | Colab L4, 13 shards, `GroupNorm(8)`, matched ANN twin to `E07`, `12 ep`, `bs=16`, `lr=1e-3` (Val mIoU `74.72%`, Test Loss `0.1716`; `best_resenc_unet_512.pt`) |
| `E09` | ConvNeXtV2-Atto + All-MLP | CNN | — | 3.81 | 7.484 MAC | 34.43 | 82.55 | 2.92 | 98.41 | 93.64 | 96.58 | 41.54 | N/A | Colab L4, 13 shards, best ep 13/15 (Val mIoU `87.26%`), `bs=16`, `lr=6e-5` + CosineAnnealingLR, ImageNet-1K `facebook/convnextv2-atto-1k-224` + `H/4` All-MLP head (`embed_dim=256`, Test Loss `0.1632`; `best_convnextv2_512.pt`) |

---

## 3. Sanity-Check Gates
- [x] `DataLoader` visual check: image + color mask overlay verified (ignore pixels clearly separated).
- [x] `U-Net` 1-batch overfit check ($\ge 95\%$ pixel accuracy on 4 images).
- [x] `SegFormer-B0` 1-batch overfit check.
- [x] `Spiking U-Net` gradient flow check (verified non-zero `enc1.conv1` grad `5.57e-07`, `19.97%` avg firing rate, and `94.51%` 1-batch overfit acc in 100 steps on M3).
