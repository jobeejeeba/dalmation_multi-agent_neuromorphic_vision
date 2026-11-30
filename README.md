# A Neuromorphic Multi-Agent Framework for Perceptual Grouping: Resolving the Dalmatian Image Problem via Biological Visual Streams

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official research repository and codebase for the CMU601 Dissertation Project at Birmingham Newman University.

---

## Overview & Perceptual Motivation

Camouflaged object detection (COD) represents one of the most fundamental challenges in computer vision. When foreground targets share near-identical spectral, chrominance, and texture properties with background clutter (the classical **Dalmatian Gestalt problem** or benthic marine organisms blending into the substrate), traditional feed-forward convolutional networks suffer catastrophic boundary degradation.

Biological visual systems resolve ambiguous bottom-up evidence through dynamic corticothalamic feedback loops. This architecture introduces a **4-Stream Neuromorphic Architecture**:
1. **Ventral Stream:** Multi-scale spatial texture representations via ResNet-50.
2. **Dorsal Stream:** Spatial patch geometry projector.
3. **Prefrontal Prior Stream:** Frozen foundation semantic priors (CLIP ViT-B/32) generating invariant object hypotheses.
4. **Pulvinar Thalamocortical Hub:** Dynamic multi-head cross-attention and gating module that routes sensory evidence guided by top-down semantic priors.

![Qualitative Comparisons](qualitative_comparisons.png)

---

## Benchmark Evaluation & Ablation Results

Evaluated on the **COD10K Test Benchmark** ($352 \times 352$ resolution) using an NVIDIA T4 GPU runtime:

| Model Configuration | mIoU ↑ | MAE ↓ | Latency (ms) | Throughput (FPS) |
| :--- | :---: | :---: | :---: | :---: |
| **Control Baseline (ResNet-50)** | 0.3914 | 0.0768 | 15.27 | 65.5 |
| **Proposed 4-Stream Neuromorphic (Full)** | **0.7044** | **0.0293** | **14.24** | **70.2** |
| *Ablation 1: Lesion Prefrontal Prior (No CLIP)* | 0.5163 | 0.0499 | 10.45 | 95.7 |
| *Ablation 2: Lesion Pulvinar Hub (Static Sum)* | 0.5626 | 0.0405 | 14.13 | 70.8 |

### Key Empirical Findings
- **+31.3% Absolute mIoU Gain:** Achieves 0.7044 mIoU, significantly outperforming the standard single-stream baseline on severe background clutter.
- **61.8% Pixel Error Reduction:** Slashing MAE from 0.0768 to 0.0293 demonstrates robust false-positive suppression.
- **Biological Lesion Validation:** Lesioning the top-down Prefrontal prior causes an immediate -18.81% drop, while replacing dynamic Pulvinar cross-attention with naive static addition causes a -14.18% drop, confirming that foundation semantics require active arbitration.
- **Real-Time Efficiency:** Operates at **70.2 FPS** (14.24 ms/frame), well above the 20–30 FPS threshold required for autonomous robotic payloads.

---

## Repository Structure
```text
├── models/
│   └── multistream_neuromorphic.py   # Full 4-Stream Architecture & Pulvinar Cross-Attention Hub
├── qualitative_comparisons.png             # Qualitative comparative segmentation panel
├── requirements.txt                  # Python dependencies
└── README.md
```
---

## Quickstart & Inference

```bash
git clone [https://github.com/jobeejeeba/dalmation_multi-agent_neuromorphic_vision.git](https://github.com/jobeejeeba/dalmation_multi-agent_neuromorphic_vision.git)
cd dalmation_multi-agent_neuromorphic_vision
pip install -r requirements.txt
```
```python
import torch
from models.multistream_neuromorphic import Neuromorphic4StreamNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Neuromorphic4StreamNet().to(device)
model.eval()

# Forward pass with random tensor [B, C, H, W]
dummy_input = torch.randn(1, 3, 352, 352).to(device)
with torch.no_grad():
    prediction_mask = model(dummy_input)

print(f"Output mask tensor shape: {prediction_mask.shape}")
```
```bibtex
@misc{neuromorphic_dalmatian_vision_2027,
  author = {Joseph Mathews},
  title = {A Neuromorphic Multi-Agent Framework for Perceptual Grouping: Resolving the Dalmatian Image Problem via Biological Visual Streams},
  year = {2027},
  publisher = {GitHub},
  howpublished = {\url{[https://github.com/jobeejeeba/dalmation_multi-agent_neuromorphic_vision](https://github.com/jobeejeeba/dalmation_multi-agent_neuromorphic_vision)}}
}
```
