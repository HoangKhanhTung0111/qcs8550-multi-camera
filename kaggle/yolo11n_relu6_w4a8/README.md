# Kaggle GPU Pipeline (Unattended): `YOLO11n` (`SiLU → ReLU`) + `W4A8-Head8` QAT

Mounts **`awsaf49/coco-2017-dataset`** (`30,263` train / `5,000` val) and **`hoangkhanhtung/yolo11n-relu-s1-fused-qcs8550`** (pre-trained Stage 1 fused checkpoint from v2, `F1=0.859 / cos=0.9976`) read-only on Kaggle NVMe — **zero download time**, **zero images written to `/kaggle/working/`**, and **`dynamo=False`** opset-17 single-file ONNX exports (~32 MB total).

## Stages (v3 resumes straight at Stage 2, ~1.5 h total on T4)
1. **Stage 1 (skipped automatically when `yolo11n_relu_s1_fused.pt` is mounted; `25` ep if run fresh):** `SiLU → ReLU` (`77/77`) multi-scale distillation with `l_person_logit` alignment → `yolo11n_relu_640_split.onnx`.
2. **Stage 2A (`10` ep, `20k` imgs/ep):** **`W4A8-Head8` QAT** (`81` `INT4` convs + `6` tiny `INT8` final head convs `cv2.*.2`, `cv3.*.2`) → `yolo11n_relu_w4a8_head8_640_split.onnx` + `yolo11n_relu_w4a8_head8_names.json`.
3. **Stage 2B (`6` ep, `20k` imgs/ep):** Pure `W4A8` QAT (all `87` trainable convs snapped to `INT4 [-7..+7]`) → `yolo11n_relu_w4a8_qat_640_split.onnx`.

## Python Kaggle API Commands
```bash
# Push (fire-and-forget; safe to shut down laptop)
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); print(api.kernels_push('kaggle/yolo11n_relu6_w4a8'))"

# Check status when back online
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); print(api.kernels_status('hoangkhanhtung/yolo11n-relu-w4a8-qat-distillation-for-qcs8550'))"

# Pull the 5 compact outputs (~32 MB)
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); api.kernels_output('hoangkhanhtung/yolo11n-relu-w4a8-qat-distillation-for-qcs8550', path='outputs/kaggle_v3')"
```
