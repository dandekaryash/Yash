# Hybrid Deep Learning Framework for Solar Panel Defect Detection (RGB + Thermal)

This project provides a **Google Colab-ready**, production-style pipeline for multi-input deep learning using TensorFlow/Keras.

It detects both:
- **Physical defects** from RGB images: `Crack`, `Dent`, `Dust`
- **Electrical faults** from thermal images: `Hotspot`, `Short Circuit`, `Diode Failure`
- Plus `Normal`

---

## 1) Dataset Layout

```text
dataset/
   RGB/
      normal/
      crack/
      dent/
      dust/
   Thermal/
      normal/
      hotspot/
      short_circuit/
      diode_failure/
```

### Pairing Rule
- RGB and thermal images are paired by **same filename stem** when both are available.
- Example:
  - `dataset/RGB/crack/panel_001.jpg`
  - `dataset/Thermal/normal/panel_001.jpg`
- You can also provide **only one modality** (only RGB or only Thermal).  
  Missing modality is auto-filled with a zero-image tensor so training/inference still works.

---

## 2) Model Design

The model uses two branches:

1. **RGB Branch (MobileNetV2 backbone)**
   - Learns texture/shape cues for visible physical defects.
2. **Thermal Branch (MobileNetV2 backbone)**
   - Learns heat-distribution patterns for electrical anomalies.
3. **Feature Fusion**
   - Concatenate branch embeddings, then dense layers for joint reasoning.
4. **Output Layer**
   - 7-way softmax classification:
     `Normal, Crack, Dent, Dust, Hotspot, Short Circuit, Diode Failure`

---

## 3) Colab Usage

1. Upload `hybrid_solar_defect_detection_colab.py` to Colab.
2. Place dataset at `/content/dataset` or mounted Drive path.
3. Update the `main("dataset")` argument if needed.
4. Run:

```python
!python hybrid_solar_defect_detection_colab.py
```

GPU is used automatically when enabled in Colab runtime.

---

## 4) Training + Evaluation

Includes:
- Data augmentation (flip, rotation, zoom)
- Early stopping + model checkpoint + LR scheduler
- Metrics: accuracy, precision, recall, F1
- Confusion matrix + classification report
- Training curves
- Sample predictions visualization

---

## 5) Thermal Anomaly Detection Concept

The script includes `visualize_temperature_anomaly()`:
- Converts thermal image to grayscale thermal-intensity map
- Uses percentile thresholding to highlight potential hotspots
- Displays overlay for quick anomaly interpretation

This helps explain why thermal modality is effective for electrical faults:
- **Hotspots** appear as localized high-temperature zones
- **Short circuits / diode failures** often cause abnormal temperature gradients
- **Electrical mismatch** is reflected by uneven thermal patterns across panel regions

---

## 6) Saved Outputs

After training:
- `hybrid_solar_defect_model.h5` (best model)
- `class_mapping.json`

Use `predict_single()` for inference with flexible inputs:

```python
# Both modalities
predict_single(model, rgb_image_path="rgb.jpg", thermal_image_path="thermal.jpg")

# Only RGB
predict_single(model, rgb_image_path="rgb.jpg")

# Only Thermal
predict_single(model, thermal_image_path="thermal.jpg")
```
