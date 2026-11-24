# SpikeNav — Learning Log & Literature Notes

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

## 2. CNN & Segmentation Mechanics
- **U-Net tensor trace:** *(fill in your verified shape trace from Side Thread 2)*
- **Why mIoU over raw pixel accuracy:** 
IoU Rock = True Positive (the ones predicted as rock that are actually rock) / False Positive (the ones predicted as rock but arent rock) + False Negative (predicted as something else and are rock instead) + True Positive
IoU Rock = 60 / 40 + 20 + 60 = 60 / 120 = 1/2 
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
