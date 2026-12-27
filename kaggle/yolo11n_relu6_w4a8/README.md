# Kaggle GPU Pipeline (Unattended): `YOLO11n` (`SiLU → ReLU`) + `W4A8-Head8` QAT

Mounts **`awsaf49/coco-2017-dataset`** (`118,287` `train2017` / `5,000` `val2017`) read-only directly on Kaggle NVMe — **zero download time** and **zero images written to `/kaggle/working/`**, so `kernels_output` downloads only 5 tiny artifacts (~32 MB).

## 3-Stage Pipeline (~2.2–2.7 h on Kaggle T4/P100)
1. **Stage 1 (`25` ep, rotating `30k` imgs/ep, `AMP fp16`):** `SiLU → ReLU` (`77/77`) multi-scale distillation with added **person-logit alignment (`l_person_logit`)** → `yolo11n_relu_640_split.onnx`.
2. **Stage 2A (`10` ep, `20k` imgs/ep):** **`W4A8-Head8` QAT** (`81` `INT4` convs + `6` tiny `INT8` final head convs `cv2.*.2`, `cv3.*.2`) → `yolo11n_relu_w4a8_head8_640_split.onnx` + `yolo11n_relu_w4a8_head8_names.json`.
3. **Stage 2B (`6` ep, `20k` imgs/ep):** Pure `W4A8` QAT (all `87` trainable convs snapped to `INT4 [-7..+7]`) → `yolo11n_relu_w4a8_qat_640_split.onnx`.

## Python Kaggle API Commands
```bash
# Push (fire-and-forget; safe to shut down laptop)
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); print(api.kernels_push('kaggle/yolo11n_relu6_w4a8'))"

# Check status when back online
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); print(api.kernels_status('hoangkhanhtung/yolo11n-relu-w4a8-qat-distillation-for-qcs8550'))"

# Pull the 5 compact outputs (~32 MB)
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); api.kernels_output('hoangkhanhtung/yolo11n-relu-w4a8-qat-distillation-for-qcs8550', path='outputs/kaggle_v2')"
```
