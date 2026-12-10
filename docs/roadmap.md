# SpikeNav: Research Roadmap

**Goal:** Reproducible benchmark and IEEE technical paper comparing CNNs, lightweight Vision Transformers, and Spiking Neural Networks (SNNs) on first-person Martian terrain segmentation (`AI4Mars`) across accuracy (`mIoU`), navigation safety (`Hazard-Miss Rate`), and 45nm `MAC/SOP` energy (`mJ`).

**Compute Setup:**
- **Local (`Apple M3`, MPS):** Data pipeline checks, architecture prototyping, energy profiling, visualization, and single-batch gradient sanity tests.
- **Cloud (`Colab Pro L4 / A100`):** Full 13-shard training runs and timestep sweeps (`T in {1, 2, 4, 8}`).

---

## Completed Milestones

### 1. Data Pipeline & CNN Baseline
- [x] `AI4Mars` parquet data pipeline (`512x512` grayscale NavCam, 4 classes: `Soil`, `Bedrock`, `Sand`, `Big Rock`, `ignore_index=255`).
- [x] Global confusion-matrix evaluator (`SegmentationMetrics`: dataset-wide `TP/FP/FN` accumulation for `mIoU` and `Hazard-Miss Rate`).
- [x] Hybrid `0.5 CrossEntropy + 0.5 SoftDice` loss handling severe class imbalance (`0.94%` `Big Rock`).
- [x] 4-stage U-Net (`base=16`, `1.94M` params) baseline trained across all 13 shards (`e01_best_unet.pt`).

### 2. Vision Transformer Baseline
- [x] ImageNet-pretrained `SegFormer-B0` (`nvidia/mit-b0`, `3.72M` params) adapted for grayscale NavCam input (`best_segformer.pt`).
- [x] Full 13-shard evaluation establishing the accuracy and safety upper bound (`82.81%` mIoU, `2.46%` Hazard-Miss).

### 3. Spiking U-Net & Timestep Sweep
- [x] Topology-matched `Spiking U-Net` (`1.94M` params) using `snnTorch` LIF neurons (`beta=0.9`, `V_th=1.0`) and `fast_sigmoid` (`slope=25`) BPTT surrogate gradients.
- [x] Timestep sweep across `T in {1, 2, 4, 8}`, tracking per-layer spike firing rates and demonstrating `GroupNorm(8)` stabilization for `T >= 2`.

### 4. Energy Profiling, Diagnostics & Initial Paper Draft
- [x] Layer-wise 45nm energy profiler (`utils/eval_energy.py`) separating encoder/skip binary `SOPs` (`0.9 pJ`) from dense and decoder `ConvTranspose2d` `MACs` (`4.6 pJ`).
- [x] Pareto frontier plots (`utils/plot_pareto.py`), qualitative inference grids (`infer.py`), and internal SNN dynamics X-ray visualizer (`utils/plot_xray.py`).
- [x] Initial 6-page IEEE LaTeX draft (`paper/main.tex` -> `paper/main.pdf`).

---

## Next Up: Experiments & Ablations

- [x] **Consistent `T=1` Normalization Ablation:** Log and compare `Spiking U-Net (T=1)` trained with `GroupNorm(8)` alongside `BatchNorm2d` to eliminate normalization asymmetry across `T in {1, 2, 4, 8}`.
- [x] **Resolution Fairness Check (`256x256`):** Train `U-Net` and `Spiking U-Net (T=4)` (and optionally `SegFormer-B0`) at `256x256` input resolution to quantify the ~4x `MAC/SOP` energy reduction vs. `Big Rock` minority-class recall trade-off.
- [ ] **All-SOP Spiking Decoder & `Spiking ResEncU-Net`:** Eliminate continuous float outputs from `ConvTranspose2d` (via `ConvTranspose2d + LIF` or `Upsample + spiking conv`) and implement a residual-encoder lightweight-decoder SNN (`ResEncU-Net`) so `T=4` reaches sub-20 mJ energy below `SegFormer-B0`.
- [ ] **Compact SOTA Segmentation Baseline & Distillation:** Survey and benchmark a recent compact 2D multiclass segmentation CNN/hybrid on the exact `AI4Mars` split, and evaluate knowledge distillation from the trained teacher into the spiking model.
- [ ] **Multi-Seed Validation:** Run multi-seed evaluations (`mean ± std`) for fine-grained intra-family differences (`T=2` vs. `T=4` and `ResEncU-Net`).

---

## Next Up: Paper & Repository Polish

- [ ] **Abbreviations Audit:** Define every acronym (`CNN`, `ViT`, `SNN`, `SWaP`, `mIoU`, `MAC`, `SOP`, `AC`, `LIF`, `BPTT`, `NavCam`, `BN`, `GN`, `DVS`, `HM`, `FR`, `MLP`, `FFN`, `CE`) at first use in both the Abstract and the Main Body.
- [ ] **Abstract & Contributions Polish:** Tighten the opening summary and bullet points for clarity and standalone takeaways.
- [ ] **Missing Primary Citations:** Add NASA/JPL references for the 4-24 minute Earth-Mars communication delay and the 2009 Spirit rover entrapment, plus dataset references (`S5Mars`, `MarsSeg`) when motivating `AI4Mars`.
- [ ] **Explicit Design Justifications:**
  - Rename/frame `4-stage U-Net (base=16, 1.94M)` cleanly; explain topological matching to isolate `ReLU -> LIF` effects and why `base=64` scales MACs by `16x`.
  - Motivate `SegFormer-B0` against Mars vision literature and `40M-100M` ViTs; clarify that `128x128` prediction + `4x` bilinear upsampling is SegFormer's native `H/4` All-MLP decoder design.
  - Explain why `AI4Mars` was chosen over `S5Mars`/`MarsSeg` (JPL-validated `test_min3` navigation hazard labels).
  - Explicitly state global `TP/FP/FN` accumulation across `test_min3` in Section II and justify `0.5 CE + 0.5 SoftDice` vs. `FocalLoss` in Section III.
- [ ] **Literature Accuracy Comparison:** Add an `mIoU` comparison against prior `AI4Mars` papers (`AI4Mars`, `Light4Mars`, `MarsSeg`, `SegMarsViT`, `iSpaRo`), noting that prior works do not report `Hazard-Miss Rate` or `45nm` energy (`mJ`).
- [ ] **Figure 2 Upgrade (`infer.py`):** Add raw `Navcam Input` as Column 1 (`Input | GT | U-Net | SegFormer-B0 | Spiking-UNet`) and tighten subplot spacing.
- [ ] **Repository README & Submission Prep:** Finalize `README.md` with exact training/evaluation commands, tables, and figures, and shortlist target IEEE/CV/robotics venues.
