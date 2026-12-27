# Kaggle GPU Pipeline: `YOLO11n` (`SiLU → ReLU`) + `W4A8` QAT for QCS8550

Per-op Hexagon HTP v73 profiling ([docs/QUANTIZATION_STUDY.md](../../docs/QUANTIZATION_STUDY.md)) revealed that **unfused `SiLU` activations consume `37.5%` of `YOLO11n` NPU cycles**, whereas `OSNet-x1.0`'s **fused `ReLU` consumes only `0.3%`**. Replacing `SiLU → ReLU` (avoiding `ReLU6` / `Clip v13` warnings in `QAIRT 2.48`) and running **multi-scale distillation + `W4A8` STE QAT** on COCO `val2017` (`4,800` train / `200` val, disjoint from EPFL & Wildtrack) prepares both `W8A8`/`MPQ-Slim` and `W4A8` HTP binaries.

## Launch via Python Kaggle API

```bash
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); print(api.kernels_push('kaggle/yolo11n_relu6_w4a8'))"
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); print(api.kernels_status('hoangkhanhtung/yolo11n-relu6-w4a8-qcs8550'))"
python -c "from kaggle.api.kaggle_api_extended import KaggleApi; api=KaggleApi(); api.authenticate(); api.kernels_output('hoangkhanhtung/yolo11n-relu6-w4a8-qcs8550', path='outputs/kaggle_out')"
```

## Outputs
- `yolo11n_relu_640_split.onnx` — distilled FP32 `YOLO11n-ReLU` split-head `[boxes(1,4,8400), scores(1,80,8400)]`
- `yolo11n_relu_w4a8_qat_640_split.onnx` — fused Conv+BN `W4A8` STE QAT checkpoint snapped to exact `INT4 [-7..+7]` per-channel grid
- `kaggle_train_summary.json` — training curves and validation metrics vs frozen FP32 `YOLO11n-SiLU` teacher
