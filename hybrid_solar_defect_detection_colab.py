"""
Hybrid Deep Learning Framework for Solar Panel Defect Detection (Google Colab Ready)

This script trains a dual-input CNN using paired RGB and thermal images to detect:
- Physical defects (RGB): crack, dent, dust
- Electrical faults (Thermal): hotspot, short circuit, diode failure

Expected dataset structure:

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

File pairing rule:
- RGB and thermal images are paired by identical filename stem.
  Example: RGB/crack/panel_001.jpg  <->  Thermal/normal/panel_001.jpg
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras import Model, layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical


# =============================
# Configuration
# =============================

SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-4

RGB_LABELS = {"normal", "crack", "dent", "dust"}
THERMAL_LABELS = {"normal", "hotspot", "short_circuit", "diode_failure"}

FINAL_CLASSES = [
    "Normal",
    "Crack",
    "Dent",
    "Dust",
    "Hotspot",
    "Short Circuit",
    "Diode Failure",
]
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(FINAL_CLASSES)}

RGB_TO_FINAL = {
    "normal": "Normal",
    "crack": "Crack",
    "dent": "Dent",
    "dust": "Dust",
}

THERMAL_TO_FINAL = {
    "normal": "Normal",
    "hotspot": "Hotspot",
    "short_circuit": "Short Circuit",
    "diode_failure": "Diode Failure",
}


@dataclass
class PairedSample:
    sample_id: str
    rgb_path: Optional[str]
    thermal_path: Optional[str]
    rgb_label: Optional[str]
    thermal_label: Optional[str]
    final_label: str


def set_seed(seed: int = 42) -> None:
    """Set reproducibility seed for Python, NumPy, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def list_images_by_stem(root_dir: Path, allowed_labels: set[str]) -> Dict[str, Dict[str, str]]:
    """
    Build map: stem -> {label, path}.

    If duplicates exist for same stem, the first discovered file is kept.
    """
    stem_map: Dict[str, Dict[str, str]] = {}
    valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for label_dir in sorted(root_dir.iterdir()):
        if not label_dir.is_dir():
            continue

        label = label_dir.name.lower().strip()
        if label not in allowed_labels:
            continue

        for img_path in label_dir.iterdir():
            if not img_path.is_file() or img_path.suffix.lower() not in valid_ext:
                continue

            stem = img_path.stem
            if stem not in stem_map:
                stem_map[stem] = {"label": label, "path": str(img_path)}

    return stem_map


def resolve_final_label(
    rgb_label: Optional[str], thermal_label: Optional[str]
) -> Optional[str]:
    """
    Resolve final class from paired RGB + thermal labels.

    Priority:
    1) Thermal non-normal class (electrical faults)
    2) RGB non-normal class (physical defects)
    3) Normal if both are normal

    Returns None for ambiguous pairings.
    """
    if thermal_label and thermal_label != "normal":
        return THERMAL_TO_FINAL.get(thermal_label)

    if rgb_label and rgb_label != "normal":
        return RGB_TO_FINAL.get(rgb_label)

    rgb_normal_or_missing = rgb_label in {None, "normal"}
    thermal_normal_or_missing = thermal_label in {None, "normal"}

    if rgb_normal_or_missing and thermal_normal_or_missing and (
        rgb_label == "normal" or thermal_label == "normal"
    ):
        return "Normal"

    return None


def build_paired_dataframe(dataset_dir: str, allow_unpaired: bool = True) -> pd.DataFrame:
    """
    Create dataframe of RGB/Thermal samples with target labels.

    If allow_unpaired=True, samples with only one modality are allowed.
    This supports datasets where you only provide a faulty image or only a normal image.
    """
    dataset_path = Path(dataset_dir)
    rgb_dir = dataset_path / "RGB"
    thermal_dir = dataset_path / "Thermal"

    if not rgb_dir.exists() or not thermal_dir.exists():
        raise FileNotFoundError(
            f"Could not find expected directories: {rgb_dir} and {thermal_dir}."
        )

    rgb_map = list_images_by_stem(rgb_dir, RGB_LABELS)
    thermal_map = list_images_by_stem(thermal_dir, THERMAL_LABELS)

    if allow_unpaired:
        sample_stems = sorted(set(rgb_map.keys()) | set(thermal_map.keys()))
    else:
        sample_stems = sorted(set(rgb_map.keys()) & set(thermal_map.keys()))

    paired_samples: List[PairedSample] = []
    skipped_ambiguous = 0

    skipped_missing_modalities = 0
    for stem in sample_stems:
        rgb_item = rgb_map.get(stem)
        thermal_item = thermal_map.get(stem)

        if rgb_item is None and thermal_item is None:
            skipped_missing_modalities += 1
            continue

        rgb_label = rgb_item["label"] if rgb_item else None
        thermal_label = thermal_item["label"] if thermal_item else None
        final_label = resolve_final_label(rgb_label, thermal_label)

        if final_label is None:
            skipped_ambiguous += 1
            continue

        paired_samples.append(
            PairedSample(
                sample_id=stem,
                rgb_path=rgb_item["path"] if rgb_item else None,
                thermal_path=thermal_item["path"] if thermal_item else None,
                rgb_label=rgb_label,
                thermal_label=thermal_label,
                final_label=final_label,
            )
        )

    if not paired_samples:
        raise ValueError(
            "No usable samples found. Check dataset folder names and labels."
        )

    df = pd.DataFrame([sample.__dict__ for sample in paired_samples])

    print(f"Total RGB images: {len(rgb_map)}")
    print(f"Total Thermal images: {len(thermal_map)}")
    print(f"Paired stems: {len(set(rgb_map.keys()) & set(thermal_map.keys()))}")
    print(f"Total candidate stems used: {len(sample_stems)}")
    print(f"Usable paired samples: {len(df)}")
    print(f"Skipped ambiguous pairs: {skipped_ambiguous}")
    print(f"Skipped empty stems: {skipped_missing_modalities}")
    print("\nFinal class distribution:")
    print(df["final_label"].value_counts())

    return df


def load_image(
    path: Optional[str], image_size: Tuple[int, int] = IMAGE_SIZE
) -> np.ndarray:
    """
    Load image and convert to float32 [0,1].

    If path is None (missing modality), returns a zero image tensor.
    """
    if path is None:
        return np.zeros((image_size[0], image_size[1], 3), dtype=np.float32)

    image = Image.open(path).convert("RGB")
    image = image.resize(image_size)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return array


def build_numpy_arrays(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load RGB and thermal arrays + one-hot labels from dataframe."""
    rgb_data = np.stack([load_image(p) for p in df["rgb_path"].tolist()])
    thermal_data = np.stack([load_image(p) for p in df["thermal_path"].tolist()])

    y_indices = np.array([CLASS_TO_INDEX[label] for label in df["final_label"].tolist()])
    y_onehot = to_categorical(y_indices, num_classes=len(FINAL_CLASSES))

    return rgb_data, thermal_data, y_onehot


def get_data_augmentation() -> tf.keras.Sequential:
    """Image augmentation pipeline used for both RGB and thermal branches."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )


def build_hybrid_model(
    image_size: Tuple[int, int] = IMAGE_SIZE,
    num_classes: int = len(FINAL_CLASSES),
    learning_rate: float = LEARNING_RATE,
) -> Model:
    """Build dual-input hybrid model with MobileNetV2 encoders and late fusion."""
    rgb_input = layers.Input(shape=(image_size[0], image_size[1], 3), name="rgb_input")
    thermal_input = layers.Input(
        shape=(image_size[0], image_size[1], 3), name="thermal_input"
    )

    augmentation = get_data_augmentation()
    rgb_aug = augmentation(rgb_input)
    thermal_aug = augmentation(thermal_input)

    rgb_base = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(image_size[0], image_size[1], 3),
        pooling="avg",
    )
    thermal_base = MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(image_size[0], image_size[1], 3),
        pooling="avg",
    )

    rgb_base.trainable = False
    thermal_base.trainable = False

    rgb_features = rgb_base(rgb_aug)
    thermal_features = thermal_base(thermal_aug)

    rgb_features = layers.Dense(256, activation="relu", name="rgb_projection")(rgb_features)
    thermal_features = layers.Dense(
        256, activation="relu", name="thermal_projection"
    )(thermal_features)

    fused = layers.Concatenate(name="fusion")([rgb_features, thermal_features])
    fused = layers.BatchNormalization()(fused)
    fused = layers.Dropout(0.4)(fused)
    fused = layers.Dense(256, activation="relu")(fused)
    fused = layers.Dropout(0.3)(fused)

    output = layers.Dense(num_classes, activation="softmax", name="class_output")(fused)

    model = Model(inputs=[rgb_input, thermal_input], outputs=output, name="HybridSolarNet")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(
    model: Model,
    x_rgb_train: np.ndarray,
    x_thermal_train: np.ndarray,
    y_train: np.ndarray,
    x_rgb_val: np.ndarray,
    x_thermal_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    output_model_path: str = "hybrid_solar_defect_model.h5",
) -> tf.keras.callbacks.History:
    """Train model with callbacks."""
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ModelCheckpoint(
            output_model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    ]

    history = model.fit(
        x=[x_rgb_train, x_thermal_train],
        y=y_train,
        validation_data=([x_rgb_val, x_thermal_val], y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )
    return history


def evaluate_model(
    model: Model,
    x_rgb_test: np.ndarray,
    x_thermal_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """Compute standard classification metrics and print detailed reports."""
    y_true = np.argmax(y_test, axis=1)
    probs = model.predict([x_rgb_test, x_thermal_test], verbose=0)
    y_pred = np.argmax(probs, axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    print("\nEvaluation Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=FINAL_CLASSES, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=FINAL_CLASSES,
        yticklabels=FINAL_CLASSES,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

    return metrics


def plot_training_curves(history: tf.keras.callbacks.History) -> None:
    """Plot train/validation accuracy and loss."""
    hist = history.history

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.plot(hist["accuracy"], label="Train Accuracy")
    plt.plot(hist["val_accuracy"], label="Val Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(hist["loss"], label="Train Loss")
    plt.plot(hist["val_loss"], label="Val Loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.show()


def show_sample_predictions(
    model: Model,
    df_samples: pd.DataFrame,
    num_samples: int = 6,
) -> None:
    """Visualize random sample predictions with RGB and thermal views."""
    sampled = df_samples.sample(min(num_samples, len(df_samples)), random_state=SEED).reset_index(
        drop=True
    )

    plt.figure(figsize=(14, 4 * len(sampled)))

    for i, row in sampled.iterrows():
        rgb_img = load_image(row["rgb_path"])
        thermal_img = load_image(row["thermal_path"])

        pred_prob = model.predict(
            [np.expand_dims(rgb_img, axis=0), np.expand_dims(thermal_img, axis=0)],
            verbose=0,
        )[0]
        pred_class = FINAL_CLASSES[int(np.argmax(pred_prob))]
        true_class = row["final_label"]

        plt.subplot(len(sampled), 2, 2 * i + 1)
        plt.imshow(rgb_img)
        plt.axis("off")
        rgb_title = "RGB"
        if row["rgb_path"] is None:
            rgb_title = "RGB (missing)"
        plt.title(f"{rgb_title} | True: {true_class}\nPred: {pred_class}")

        plt.subplot(len(sampled), 2, 2 * i + 2)
        plt.imshow(thermal_img)
        plt.axis("off")
        thermal_title = "Thermal View"
        if row["thermal_path"] is None:
            thermal_title = "Thermal (missing)"
        plt.title(thermal_title)

    plt.tight_layout()
    plt.show()


def visualize_temperature_anomaly(thermal_path: str, hotspot_percentile: float = 97.0) -> None:
    """
    Simple thermal anomaly visualization.

    Concept:
    - Convert thermal image to grayscale intensity map.
    - High-intensity pixels approximate hotter regions.
    - Pixels above percentile threshold are highlighted as potential hotspots.
    """
    img = Image.open(thermal_path).convert("L").resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32)

    threshold = np.percentile(arr, hotspot_percentile)
    hotspot_mask = arr >= threshold

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(arr, cmap="inferno")
    plt.title("Thermal Intensity Map")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(hotspot_mask, cmap="hot")
    plt.title(f"Hotspot Mask (>{hotspot_percentile}th %)" )
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(arr, cmap="gray")
    plt.imshow(np.ma.masked_where(~hotspot_mask, hotspot_mask), cmap="autumn", alpha=0.6)
    plt.title("Overlay: Potential Electrical Anomaly")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def predict_single(
    model: Model,
    rgb_image_path: Optional[str] = None,
    thermal_image_path: Optional[str] = None,
) -> Tuple[str, float, Dict[str, float]]:
    """
    Predict final class for one sample.

    You can provide:
    - both rgb_image_path and thermal_image_path
    - only rgb_image_path
    - only thermal_image_path
    """
    if rgb_image_path is None and thermal_image_path is None:
        raise ValueError("Provide at least one input image path (RGB or Thermal).")

    rgb = load_image(rgb_image_path)
    thermal = load_image(thermal_image_path)

    probs = model.predict([np.expand_dims(rgb, 0), np.expand_dims(thermal, 0)], verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = FINAL_CLASSES[pred_idx]
    confidence = float(probs[pred_idx])

    prob_dict = {FINAL_CLASSES[i]: float(probs[i]) for i in range(len(FINAL_CLASSES))}
    return pred_class, confidence, prob_dict


def main(dataset_dir: str = "dataset") -> None:
    """End-to-end training and evaluation pipeline."""
    set_seed(SEED)

    print("TensorFlow version:", tf.__version__)
    print("Available GPUs:", tf.config.list_physical_devices("GPU"))

    # Data loading with optional unpaired support
    df = build_paired_dataframe(dataset_dir, allow_unpaired=True)

    # Stratified train/val/test split
    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        random_state=SEED,
        stratify=df["final_label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=SEED,
        stratify=temp_df["final_label"],
    )

    print(f"\nTrain size: {len(train_df)} | Val size: {len(val_df)} | Test size: {len(test_df)}")

    x_rgb_train, x_thermal_train, y_train = build_numpy_arrays(train_df)
    x_rgb_val, x_thermal_val, y_val = build_numpy_arrays(val_df)
    x_rgb_test, x_thermal_test, y_test = build_numpy_arrays(test_df)

    # Model building
    model = build_hybrid_model()
    model.summary()

    # Training
    history = train_model(
        model,
        x_rgb_train,
        x_thermal_train,
        y_train,
        x_rgb_val,
        x_thermal_val,
        y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        output_model_path="hybrid_solar_defect_model.h5",
    )

    # Evaluation
    evaluate_model(model, x_rgb_test, x_thermal_test, y_test)
    plot_training_curves(history)
    show_sample_predictions(model, test_df, num_samples=6)

    # Thermal anomaly concept demo using one sample
    if len(test_df) > 0:
        sample_thermal = test_df.iloc[0]["thermal_path"]
        visualize_temperature_anomaly(sample_thermal)

    # Save class mapping for downstream inference
    with open("class_mapping.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_to_index": CLASS_TO_INDEX,
                "index_to_class": {v: k for k, v in CLASS_TO_INDEX.items()},
            },
            f,
            indent=2,
        )

    print("\nSaved model: hybrid_solar_defect_model.h5")
    print("Saved class mapping: class_mapping.json")

    # Example single prediction (uncomment and edit paths as needed)
    # pred_class, confidence, all_probs = predict_single(
    #     model,
    #     rgb_image_path="dataset/RGB/crack/example_1.jpg",
    #     thermal_image_path="dataset/Thermal/normal/example_1.jpg",
    # )
    # print(pred_class, confidence)
    # print(all_probs)


if __name__ == "__main__":
    # For Colab, set dataset_dir to your mounted Drive path if needed.
    # Example: main('/content/drive/MyDrive/dataset')
    main("dataset")
