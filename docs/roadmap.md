# SpikeNav — Research Roadmap (Nov 24 – Dec 12, 2026)

**Goal:** Produce a reproducible benchmark repo and a 4-page arXiv-style technical report comparing **CNNs**, **lightweight Vision Transformers**, and **Spiking Neural Networks (SNNs)** on **first-person Martian terrain segmentation (AI4Mars)**—evaluating both **accuracy (mIoU)** and **compute/energy efficiency (FLOPs vs. Synaptic Operations / SOPs)**.

**Compute Workflow:**
- **Local (MacBook Air M3, 16 GB, MPS):** Code authoring, architecture learning, DataLoader checks, 20-line LIF experiments, and *"overfit 1 batch"* sanity checks.
- **Cloud (Colab Pro L4 / A100 via VS Code):** Full training epochs across all 13 shards, SegFormer-B0 runs, and SNN timestep sweeps ($T \in \{1, 2, 4, 8\}$).

---

## Thread Organization (Mission Control + 4 Focused Side Threads)

- **Main Thread (Mission Control & Paper):** High-level planning, syncing results from `EXPERIMENTS.md`, designing ablations, Pareto analysis, and writing the technical report.
- **Side Thread 1 — Data & AI4Mars:** Inspect dataset splits, label schema (4 classes + unlabeled ignore mask), class imbalance, augmentations, and PyTorch `Dataset`/`DataLoader`.
- **Side Thread 2 — CNN & U-Net:** Learn encoder–decoder tensor shapes, build U-Net from scratch in PyTorch, implement pixel-wise mIoU + Cross-Entropy/Dice loss, and run the CNN baseline.
- **Side Thread 3 — ViT / SegFormer:** Learn patch embeddings & lightweight self-attention, adapt SegFormer-B0 as the modern Transformer baseline.
- **Side Thread 4 — SNNs & Energy:** Build a minimal LIF + surrogate-gradient loop from scratch, implement Spiking U-Net (`snnTorch`/`SpikingJelly`), sweep $T$, and compute firing sparsity + SOPs energy.

---

## 18-Day Sprint Schedule

### Phase 1: Data & CNN Foundations (Days 1–4 | Nov 24–27)
- [x] **Read (selective):** *AI4Mars* (Swan et al., CVPRW 2021) — dataset splits, classes (`Soil, Bedrock, Sand, Big Rock`), ignore mask handling.
- [x] **Learn:** PyTorch `Dataset`/`DataLoader`, `nn.Conv2d` / `MaxPool2d` / `Upsample` / skip connections, `CrossEntropyLoss(ignore_index=...)`, pixel-wise mIoU.
- [x] **Build (yourself):** Clean `dataset.py`, `unet.py`, `metrics.py`, and `train.py` with automatic device selection (`cuda` > `mps` > `cpu`).
- [x] **Gate:** Overfit 1 single batch on M3 MPS to ~95%+ pixel accuracy (proves zero bugs in shapes, masks, and gradients) before any Kaggle run.

### Phase 2: Baselines & ViT Comparison (Days 5–7 | Nov 28–30)
- [x] **Learn:** Class imbalance losses (Dice / Focal), how **SegFormer-B0** (MiT encoder + MLP decoder) works without heavy positional encodings.
- [x] **Read (selective):** *SegFormer* (Xie et al., NeurIPS 2021, Section 3).
- [x] **Run (Colab Pro):** Full AI4Mars training for custom U-Net + SegFormer-B0; log per-class IoU and confusion matrices in `EXPERIMENTS.md`.

### Phase 3: SNN Core & Spiking U-Net (Days 8–12 | Dec 1–5)
- [x] **Learn:** Leaky Integrate-and-Fire (LIF) neuron ($V[t], \beta, V_{\text{th}}$), why step functions break backprop, surrogate gradients (BPTT), direct vs. rate encoding.
- [x] **Read (selective):** 1 Spiking Semantic Segmentation paper (for SOPs & energy model equations).
- [x] **Build (yourself):**
  1. Standalone 20-line LIF + surrogate-gradient toy test locally on M3.
  2. Spiking U-Net (`snnTorch` or `SpikingJelly`) matching your CNN U-Net topology as closely as possible for fair comparison.
- [x] **Run (Colab Pro):** Timestep sweep $T \in \{1, 2, 4, 8\}$; measure average spike firing rate per layer.

### Phase 4: Ablations & Energy Analysis (Days 13–16 | Dec 6–9)
- [x] **Compute:** Parameter count, MACs/FLOPs (CNN/ViT) vs. **SOPs** (SNN), and theoretical energy ($E_{\text{MAC}}$ vs. $E_{\text{AC}}$) at each $T$.
- [x] **Analyze:** Run `infer.py` across all models (`U-Net`, `SegFormer-B0`, `Spiking U-Net`) for side-by-side failure-mode visual overlays (Input / Ground Truth / U-Net / SegFormer / Spiking U-Net) + **X-Ray Feature/Spike Visualizer** (`V[t]` vs. `S[t]` sparsity, `T=1/4/8` bit-precision grayscale progression, multi-step prediction sharpening, and SegFormer `F1–F4` stage maps).
- [x] **Plot:** Accuracy (mIoU) vs. Energy/Compute **Pareto frontier** (`utils/plot_pareto.py` -> `data/preview/pareto_frontier.png`).

### Phase 5: Report & Application Polish (Days 17–18 | Dec 10–12)
- [ ] **Write:** 4-page LaTeX technical report (`paper/main.tex` -> PDF) with Abstract, Method, Experimental Setup, Quantitative Table, Pareto Plot, and Limitations.
- [ ] **Polish:** Reproducible `README.md` with exact commands, tables, figures, and crisp CV bullet points ready for the Google Research Intern deadline.
