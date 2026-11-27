# SpikeNav - Learning Log & Literature Notes

Use this file to sync verified facts, formulas, and design decisions across your side threads so nothing gets lost.

---

## 1. Dataset Notes (AI4Mars)
- **Paper:** Swan et al., *"AI4Mars: A Dataset for Terrain-Aware Autonomous Driving on Mars"* (CVPRW 2021)
- **Label mapping & ignore index:** *we will ignore index 255 so the model won't backprop on it. either way we will use the masks to throw away predictions where mask == 1. 364/1395 rows don't have labels in the train dataset so we'll just drop them. labels: 0 - Soil, 1 - Bedrock, 2 - Sand, 3 - Big Rock, 255 - Ignore*
- **Class distribution / imbalance observations:**

| Class | Train % (valid px) | `test_min3` % (valid px) |
| --- | :---: | :---: |
| `0` Soil | 34.5% | 51.3% |
| `1` Bedrock | 50.9% | 22.4% |
| `2` Sand | 13.7% | 26.2% |
| `3` Big Rock | 0.94% | 0.06% |

## 1.5 Recent SOTA Literature (2024-2026)
Most newer papers on AI4Mars focus on getting higher mIoU, cutting parameters with lightweight Vision Transformers, or adding explainability, not on Spiking Neural Networks or navigation hazard asymmetry. Here is what they actually did and got:

| Paper (Year / Venue) | What they wanted to fix (Purpose) | What they used & achieved |
| :--- | :--- | :--- |
| **Light4Mars** (2024, *ISPRS*) | Global attention in ViTs is too heavy for a rover, so make a tiny transformer for unstructured Mars terrain. | Used Squeeze Window Attention; base is ~2.57M params, and the Tiny (`Light4Mars-T`) version hits ~74.15% mIoU with only ~0.1M params and ~0.53 GFLOPs on Mars benchmarks. |
| **MarsSeg** (2024, *IEEE TGRS*) | Standard DeepLabv3+ loses small rocks and sharp edges, so preserve multi-level local details. | Combined Mini-ASPP, Polarized Self-Attention, and SegFormer-style cues; clearly beat DeepLabv3+ mIoU on Mars surfaces, especially on small rocks. |
| **SegMarsViT** (2024, *MDPI*) | Balance mIoU with edge-level params/FLOPs on AI4Mars. | Hit ~68.4% mIoU on AI4Mars-MSL (~8.54M params, 5.6G FLOPs), with an `xxs` version dropping down to 1.84M params and 1.16G FLOPs. |
| **S⁵Mars** (2024, *IEEE TGRS*) | Labeling Mars photos takes too much manual work, so learn from mostly unlabeled frames. | Semi-supervised framework evaluated on S⁵Mars and AI4Mars; beat fully-supervised baselines while using minimal manual labels. |
| **Transformers vs. CNNs** (2025, *iSpaRo*) | Directly check if ViTs actually beat CNNs for Mars rover terrain segmentation. | Benchmarked SegFormer, Mask2Former, and UPerNet against DeepLabv3+ on AI4Mars + LabelMars; showed hierarchical ViTs (like SegFormer) give better global context and cleaner boundaries. |
| **SD-SHAP** (Apr 2026) | Rovers shouldn't trust black-box segmentation blindly, so explain *why* the model picked each terrain region. | Region-level Shapley explanations tested on AI4Mars; beat standard SHAP and LIME on stability and output alignment. |

**Where SpikeNav fits:** Everyone in 2024-2026 is still using conventional ANNs (CNNs/ViTs) and mostly optimizing mIoU or XAI, while SNN segmentation papers only test on Earth datasets (Cityscapes, VOC, DSEC). I'm not trying to beat a big ViT on pure GPU mIoU; I'm mapping the mission-fit trade-off across CNN, lightweight ViT (SegFormer-B0), and SNN (Spiking U-Net) on **mIoU + Hazard-Miss Rate (not dying on Sand/Big Rock) + Energy (SOPs in mJ)**.

## 2. CNN & Segmentation Mechanics
- **U-Net tensor trace:** 
(B, 1, 512, 512) → enc1 (16, 512²) → enc2 (32, 256²) → enc3 (64, 128²) → enc4 (128, 64²) → bottleneck (256, 32²) → dec4 (128, 64²) → dec3 (64, 128²) → dec2 (32, 256²) → dec1 (16, 512²) → 1×1 head (B, 4, 512, 512)
- **U-Net mechanics:**
  - **DoubleConv (used in encoder, bottleneck, and decoder):** Runs two 3×3 Conv2d (padding=1) + BatchNorm2d + ReLU layers back-to-back. The first Conv2d has out_ch separate learnable 3×3×in_ch filters, where each filter slides across the input feature map (raw image at step 0 or previous activations), takes dot products, and outputs 1 new channel. The second Conv2d keeps out_ch unchanged to refine feature extraction over a 5×5 effective view.
  - **BatchNorm2d & ReLU:** BatchNorm2d normalizes each channel's **activations** across the batch to mean 0 and std 1 (with learned scale/shift) to prevent vanishing/exploding gradients and keep inputs centered for ReLU. ReLU zeroes out negative totals and adds non-linearity.
  - **Encoder staircase (encK = forward step, MaxPool2d(2) = downward step):** MaxPool2d takes the max in each 2×2 window, cutting H and W in half without changing channels. Reducing dimensions **zooms out**: a 3×3 filter on 512×512 only sees tiny pixel details, whereas a 3×3 filter at the 32×32 bottleneck (highest channels, lowest resolution) sees the big picture across wide terrain context.
  - **Decoder & skip connections:** Each decoder rung starts with ConvTranspose2d (learnable 2× upsampling, transpose of stride-2 conv), which doubles H and W and cuts channels in half. Then torch.cat concatenates the saved pre-pool encoder features (e4..e1) onto the upsampled tensor so the model gets both high-res spatial boundaries and deep context before the decoder DoubleConv fuses them and cuts channels back down.
  - **Classification head (1×1 Conv2d):** Maps the final 16 channels at 512×512 into the 4 raw class logits (Soil, Bedrock, Sand, Big Rock) with no ReLU.
- **Why mIoU over raw pixel accuracy:** 
IoU Rock = True Positive (the ones predicted as rock that are actually rock) / (False Positive (the ones predicted as rock but arent rock) + False Negative (predicted as something else and are rock instead) + True Positive)
IoU Rock = 60 / (40 + 20 + 60) = 60 / 120 = 1/2 *(mIoU averages per-class IoU equally so 0.94%/0.06% Big Rock still carries 25% of the score)*
## 3. ViT / SegFormer Notes
- **Paper:** Xie et al., *"SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers"* (NeurIPS 2021)
- **Key mechanism:** *(fill in from Side Thread 3)*

## 4. SNN & Energy Model Notes
- **LIF equations:**
  $$V[t] = \beta V[t-1] + W X[t] - S[t-1] V_{\text{th}}$$
  $$S[t] = \Theta(V[t] - V_{\text{th}})$$
- **Energy calculation convention (from reference paper):**
  - $E_{\text{ANN}} = \text{FLOPs} \times E_{\text{MAC}}$
  - $E_{\text{SNN}} = \text{FLOPs}_{\text{first}} \times E_{\text{MAC}} + \sum_{l>1} \text{SOPs}_l \times E_{\text{AC}}$
  - *(Verify exact Horowitz 45nm constants $E_{\text{MAC}} = 4.6\text{ pJ}$, $E_{\text{AC}} = 0.9\text{ pJ}$ against your chosen reference SNN paper!)*
