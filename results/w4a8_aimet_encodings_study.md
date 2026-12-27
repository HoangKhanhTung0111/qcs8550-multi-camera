# Exact AIMET `encodings.json` Recovery for `YOLO11n-ReLU W4A8` — QCS8550 HTP v73

- **Device / SDK:** `Linux-5.15.170-qki-consolidate-android13-8-gc89036d1e64a-dirty-aarch64-with-glibc2.35` | `QAIRT 2.48.0.260626` (pinned `cpu5` Prime `3.19 GHz` for microbenchmarks)
- **Protocol:** `30` warmup / `200` timed iterations, `48` EPFL indoor frames vs `YOLO11n-SiLU FP32`

## 1. Compiler Verification (`qairt-dlc-info -d`)

| DLC | `dfl.conv` | `model.0` ch0 (`s` vs exp) | `cv3.0.2` Weight | `cv3.0.2` Out | `boxes` Out | Pass |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `y11_relu_h8_aimet_a8` | `bw8` (`s=0.1181`) | `bw4` (`1.1863` vs `1.1863`) | `per_channel(80ch, bw={'8'})` | `uFxp_8` | `uFxp_8` | **YES** |
| `y11_relu_h8_aimet_mpq` | `bw8` (`s=0.1181`) | `bw4` (`1.1863` vs `1.1863`) | `per_channel(80ch, bw={'8'})` | `uFxp_16` | `uFxp_16` | **YES** |
| `y11_relu_pw4_aimet_mpq` | `bw8` (`s=0.1181`) | `bw4` (`1.1808` vs `1.1808`) | `per_channel(80ch, bw={'4'})` | `uFxp_16` | `uFxp_16` | **YES** |

## 2. Before → After Microbenchmark vs `YOLO11n-SiLU FP32`

| Variant | Size (MB) | Spill (MB) | Raw (ms) | E2E (ms) | P | R | Mean IoU | MAE (px) | Box SQNR | Score SQNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SiLU W8A8 (Stock) | 3.09 | 0.00 | 4.45 | 6.59 | 1.0000 | 1.0000 | 0.8868 | 2.44 | 30.7 dB | 18.8 dB |
| ReLU W8A8 (v3 NCHW) | 2.95 | 0.00 | 3.85 | 6.63 | 0.9701 | 0.9701 | 0.8487 | 3.48 | 25.1 dB | 3.7 dB |
| ReLU W4A8-Head8 (Old Override) | 1.79 | 0.00 | 3.89 | 6.49 | 0.5670 | 0.8862 | 0.6802 | 7.44 | 23.2 dB | 2.0 dB |
| ReLU W4A8-Head8 (AIMET A8) | 1.79 | 0.00 | 3.78 | 6.46 | 0.9314 | 0.9760 | 0.8308 | 4.14 | 23.9 dB | 2.1 dB |
| ReLU W4A8-Head8 (AIMET+MPQ16) | 1.85 | 0.00 | 4.38 | 6.74 | 0.9368 | 0.9760 | 0.8715 | 3.21 | 24.0 dB | 2.0 dB |
| ReLU Pure-W4A8 (AIMET+MPQ16) | 1.83 | 0.00 | 4.25 | 6.69 | 0.9205 | 0.9701 | 0.8455 | 3.44 | 23.2 dB | 2.5 dB |

## 3. HTP v73 Execute Time (`qnn-profile-viewer`)

| Variant | Accel (µs) | No-Wait (µs) | HVX | Activation % | DFL % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ReLU W4A8-Head8 (AIMET A8) | 2579.0 | 2513.0 | 4 | 30.9% | 11.7% |
| ReLU W4A8-Head8 (AIMET+MPQ16) | 3247.0 | 3168.0 | 4 | 30.9% | 13.6% |
| ReLU Pure-W4A8 (AIMET+MPQ16) | 3224.0 | 3155.0 | 4 | 30.9% | 13.5% |

## 4. End-to-End 4-Cam GStreamer MTMCT (`EPFL 6p`, `2,955` frames — FULL `W4A8`)

| Pipeline | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU W4A8-Head8 (AIMET A8) + OSNet W4A8-QAT | 27.45 | 57.69 | 13.10 | 29.31 | 61.55 | 76 | 55.0 | 219.9 |
| ReLU W4A8-Head8 (AIMET+MPQ16) + OSNet W4A8-QAT | 30.70 | 57.93 | 16.31 | 36.15 | 64.50 | 71 | 49.9 | 199.5 |
| ReLU Pure-W4A8 (AIMET+MPQ16) + OSNet W4A8-QAT | 27.91 | 59.61 | 13.15 | 27.15 | 67.44 | 73 | 50.0 | 200.1 |
