# Kaggle GPU Pipeline: `YOLO11n` (`SiLU → ReLU6`) + Split-Head ONNX for QCS8550

Per-op Hexagon HTP v73 profiling ([docs/QUANTIZATION_STUDY.md](../../docs/QUANTIZATION_STUDY.md)) revealed that **unfused `SiLU` activations consume `37.5%` of `YOLO11n` NPU cycles**, whereas `OSNet-x1.0`'s **fused `ReLU` consumes only `0.3%`**. Replacing `SiLU → ReLU6` requires GPU fine-tuning on COCO — ideal for Kaggle's free T4/P100 GPU.

## 3-Step Launch

1. **Configure Kaggle API Key** (download from *Kaggle → Settings → Create New Token*):
   - Place `kaggle.json` at `~/.kaggle/kaggle.json` (Windows: `C:\Users\<user>\.kaggle\kaggle.json`).
   - Edit `YOUR_KAGGLE_USERNAME` in [kernel-metadata.json](kernel-metadata.json).

2. **Push & Run on Kaggle GPU:**
   ```bash
   kaggle kernels push -p kaggle/yolo11n_relu6_w4a8
   kaggle kernels status YOUR_KAGGLE_USERNAME/yolo11n-relu6-w4a8-qcs8550
   ```
   *(Default `YOLO_DATA=coco128.yaml` for quick sanity check; set `YOLO_DATA=coco.yaml` and `YOLO_EPOCHS=50` for full COCO fine-tuning.)*

3. **Download Split-Head ONNX & Compile on QCS8550:**
   ```bash
   kaggle kernels output YOUR_KAGGLE_USERNAME/yolo11n-relu6-w4a8-qcs8550 -p models/
   scp models/yolo11n_relu6_640_split.onnx root@100.66.59.65:/root/qcs8550-multi-camera/models/
   # Compile W8A8 / MPQ-Slim / W4A8 with QAIRT 2.48 & profile via qnn-profile-viewer
   ```
