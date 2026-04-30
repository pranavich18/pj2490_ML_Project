# SVG Scaling Laws — Notebook Guide

**CS-GY 6923 Optional Project · NYU Tandon School of Engineering · Spring 2026**
**Pranav Joshi · NetID: pj2490**

## File Overview

```
notebooks/
├── pj2490-ML_Optional_Project.ipynb   # Main self-contained Colab notebook (run this)
├── pj2490-ML_Optional_Project.pdf     # Full project report with results and analysis
├── README.md                          # This file
└── svg_scaling_results/               # All output artefacts produced by the notebook
    ├── sp_results.json                # SP val/train losses and timing for all 5 sizes
    ├── mup_results.json               # µP val/train losses and timing for all 5 sizes
    ├── final_summary.json             # Power-law fit, perplexity, generation metrics
    ├── lr_sweep_sp.png                # SP LR sweep curve
    ├── lr_sweep_comparison.png        # SP vs µP LR sweep comparison
    ├── training_curves.png            # Train/val loss curves for all 10 models
    ├── scaling_curves.png             # Val loss vs parameter count with power-law fit
    ├── length_dist.png                # SVG character-length distribution
    └── samples/
        ├── uncond_t0.5_*.svg          # 10 unconditional samples at temperature 0.5
        ├── uncond_t0.8_*.svg          # 10 unconditional samples at temperature 0.8
        ├── uncond_t1.0_*.svg          # 10 unconditional samples at temperature 1.0
        └── prefix_*_*.svg            # 10 prefix-conditioned completions (5 prefixes × 2)
```

## How to Reproduce Results

### 1. Open in Google Colab

Upload `pj2490-ML_Optional_Project.ipynb` to [colab.research.google.com](https://colab.research.google.com). The notebook is configured for **Colab Pro with A100 GPU**.

### 2. Mount Google Drive (recommended)

Run the **Drive mount cell** near the top. Checkpoints will be saved to `MyDrive/svg_scaling/checkpoints/` so training survives session disconnects. If Drive mounting fails the notebook falls back to `/content/checkpoints` (local only).

### 3. Run cells top to bottom

| Cell(s) | What it does | Estimated time (A100) |
|---|---|---|
| Install / Imports / Config | Install deps, set paths | ~2 min |
| Download | Pull 3 HuggingFace SVG datasets | ~5 min |
| Preprocess | Clean SVGs, split 98/1/1, write `.txt` files | ~3 min |
| Tokenizer / Encode | Train BPE (vocab 4096), write `.bin` files | ~5 min |
| LR Sweep | 6 LR candidates × 2000 steps on Tiny model | ~5 min |
| SP Tiny–XL (5 cells) | Full-epoch SP training per model size | 2–10 min each |
| SP Save / Plot | Save `sp_results.json`, draw training curves | <1 min |
| µP Setup / LR Sweep | Install mup, sweep on Tiny proxy | ~5 min |
| µP Tiny–XL (5 cells) | Full-epoch µP training per model size | 3–25 min each |
| µP Save | Save `mup_results.json`, print summary | <1 min |
| Power-law Fit | Fit L = a·N^(-α) + c, draw scaling curves | <1 min |
| Best Model / Generation | Load SP XL best checkpoint, generate SVGs | ~5 min |
| Evaluation | XML validity, render rate, perplexity | ~2 min |
| Save Results / Download | Zip everything into `svg_scaling_results.zip` | <1 min |

### 4. Resuming after a disconnect

Each model training cell checks for a `*_final.pt` checkpoint before training. If it exists the cell loads results from disk and skips training. Mid-run progress is saved every 200 steps to `*_latest.pt` on Drive and resumes automatically on the next run.

## Key Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| Vocab size | 4096 | Covers SVG keywords and coordinate subwords; small enough for Tiny model |
| Context window | 512 tokens | Fits most short-to-medium SVGs after preprocessing |
| Batch size | 32 | ~16K tokens/step; practical on a single A100 |
| Best LR (SP & µP) | 3.16 × 10⁻³ | Identified by sweep on Tiny; transfers to all µP sizes |
| β₂ | 0.95 | Faster second-moment decay; better for cosine-decay schedules |
| Weight decay | 0.1 | L2 regularisation on weight matrices, not embeddings |
| Warmup steps | 200 | Avoids large gradient on first step near random initialisation |
| Save every | 200 steps | Checkpoint frequency to Drive for disconnect resilience |

## Results Summary

### SP Scaling

| Model | Params | Val Loss |
|---|---|---|
| Tiny | 1.4M | 0.556 |
| Small | 3.5M | 0.511 |
| Medium | 12.4M | 0.522 |
| Large | 33.8M | 1.533 ← LR instability |
| XL | 88.5M | 2.030 ← LR instability |

Power law (stable models): **L = 1.135 · N⁻¹·⁷³¹ + 1.030**

### µP Scaling

| Model | Params | Val Loss |
|---|---|---|
| Tiny | 1.9M | 0.563 |
| Small | 4.3M | 0.523 |
| Medium | 14.0M | 0.506 |
| Large | 35.9M | 0.491 |
| XL | 91.6M | **0.489** |

µP achieves monotonic improvement across all sizes with the same LR — no per-size tuning needed.

**Test perplexity (SP XL best checkpoint): 2.37**
