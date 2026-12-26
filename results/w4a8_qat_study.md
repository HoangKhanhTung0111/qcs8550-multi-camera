# OSNet-x1.0 `W4A8` Study: Naive PTQ vs Data-Free CLE vs Cosine-Distillation QAT (QCS8550 HTP v73)

- **Training GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (disjoint `EPFL 6p` frames `1850..2950`, BN-fold + Data-Free CLE + 15-epoch Cosine/MSE distillation + INT4 weight snapping)
- **Evaluation Target:** QCS8550 Hexagon HTP `v73` (`QAIRT 2.48.0.260626`, pinned `cpu5` Prime `3.19 GHz`, `30` warmup + `200` timed)
- **Evaluation Splits:** Held-out `EPFL 6p` (`400..1799`, `90` crops + `15/30` isolated pairs) & **100% OOD `Wildtrack 1080p`** (`90` outdoor crops)

## 1. Single-Model Quantization Recovery (`256×128`, 512-d L2-norm)

| Model | Size | Spill | Raw (ms) | Held-Out EPFL Cos | EPFL SQNR | Margin | AUC | **OOD Wildtrack Cos** | **OOD SQNR** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OSNet-x1.0 W8A8 (per-ch ref)** | 2.67 MB | 0.00 MB | 0.82 | **0.9850** | **15.2 dB** | +0.3368 | **0.9800** | **0.9854** | **15.3 dB** |
| **OSNet-x1.0 W4A8 (Naive PTQ)** | 1.85 MB | 0.00 MB | 0.81 | **0.5650** | **0.6 dB** | +0.1853 | **0.9911** | **0.6216** | **1.2 dB** |
| **OSNet-x1.0 W4A8 (Data-Free CLE)** | 1.84 MB | 0.00 MB | 0.82 | **0.5725** | **0.7 dB** | +0.1813 | **0.9933** | **0.6245** | **1.2 dB** |
| **OSNet-x1.0 W4A8 (CLE + Cosine-QAT)** | 1.85 MB | 0.00 MB | 0.82 | **0.9016** | **7.1 dB** | +0.2881 | **0.9578** | **0.8752** | **6.0 dB** |

## 2. End-to-End 4-Cam GStreamer MTMCT (`EPFL 6p`, `2,955` frames, `+ YOLO11n W8A8`)

| ReID Model | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OSNet-x1.0 W8A8 (per-ch ref)** | **43.13** | 63.55 | 29.28 | **55.60** | 78.78 | 41 | 186.8 |
| **OSNet-x1.0 W4A8 (Naive PTQ)** | **41.48** | 63.74 | 27.02 | **49.60** | 79.20 | 41 | 187.6 |
| **OSNet-x1.0 W4A8 (Data-Free CLE)** | **40.75** | 63.74 | 26.09 | **45.80** | 79.41 | 40 | 181.6 |
| **OSNet-x1.0 W4A8 (CLE + Cosine-QAT)** | **41.10** | 63.63 | 26.59 | **49.75** | 79.62 | 38 | 181.9 |
