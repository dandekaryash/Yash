"""
Solar Panel Fault Detection using TensorFlow/Keras + MobileNetV2.

This script is designed to be beginner-friendly and Google Colab compatible.
It supports:
- Loading labeled images from folder structure
- Train/validation/test split
- Preprocessing + optional augmentation
- Transfer learning with MobileNetV2
- Training plots
- Evaluation (accuracy, precision, recall, confusion matrix)
- Inference on new images with human-readable recommendations
- Optional Grad-CAM heatmap visualization
- Model saving/loading

Expected dataset directory structure:

dataset_root/
    healthy/
        img1.jpg
        img2.jpg
    cracked/
        img3.jpg
    hotspot/
        img4.jpg
    dusty/
        ...
    disconnected_cells/
        ...
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


# -----------------------------
# Reproducibility helpers
# -----------------------------
def set_seed(seed: int = 42) -> None:
    """Set random seeds to improve reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# -----------------------------
# Configuration
# -----------------------------
@dataclass
class Config:
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 1e-4
    test_size: float = 0.15
    val_size: float = 0.15
    use_augmentation: bool = True
    seed: int = 42


# -----------------------------
# Fault metadata (domain logic)
# -----------------------------
FAULT_SEVERITY: Dict[str, str] = {
    "healthy": "Low",
    "dusty": "Medium",
    "cracked": "High",
    "hotspot": "High",
    "disconnected cells": "High",
    "disconnected_cells": "High",
}


def standardize_label(label: str) -> str:
    """Normalize class names for consistent mapping/reporting."""
    return label.strip().lower().replace("-", " ")


def panel_status_from_severity(severity: str) -> str:
    """Map severity to status label."""
    if severity == "Low":
        return "Healthy"
    if severity == "Medium":
        return "Minor Fault – Maintenance Required"
    return "Critical Fault – Replace Panel"


def recommendation_from_severity(severity: str) -> str:
    """Map severity to final recommendation."""
    if severity == "Low":
        return "No Action"
    if severity == "Medium":
        return "Repair / Clean / Maintenance"
    return "Replace Panel"


# -----------------------------
# Dataset loading and split
# -----------------------------
def collect_image_paths(dataset_dir: str) -> Tuple[List[str], List[str], List[str]]:
    """
    Collect image file paths and labels from a directory tree.

    Returns:
        filepaths: all valid image paths
        labels: label corresponding to each image path
        class_names: sorted unique class names
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    filepaths: List[str] = []
    labels: List[str] = []

    class_dirs = sorted([p for p in dataset_path.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError("No class subdirectories found inside dataset directory.")

    for class_dir in class_dirs:
        class_name = class_dir.name
        for img_path in class_dir.rglob("*"):
            if img_path.suffix.lower() in valid_exts:
                filepaths.append(str(img_path))
                labels.append(class_name)

    if not filepaths:
        raise ValueError("No valid image files found in dataset.")

    class_names = sorted(list(set(labels)))
    return filepaths, labels, class_names


def split_dataset(
    filepaths: List[str],
    labels: List[str],
    test_size: float,
    val_size: float,
    seed: int,
) -> Tuple[Tuple[List[str], List[str]], Tuple[List[str], List[str]], Tuple[List[str], List[str]]]:
    """
    Split data into train/val/test while preserving label distribution.

    val_size is interpreted as overall fraction of full dataset.
    """
    x_temp, x_test, y_temp, y_test = train_test_split(
        filepaths,
        labels,
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )

    # Convert overall val fraction to fraction of remaining data
    val_fraction_of_temp = val_size / (1.0 - test_size)

    x_train, x_val, y_train, y_val = train_test_split(
        x_temp,
        y_temp,
        test_size=val_fraction_of_temp,
        random_state=seed,
        stratify=y_temp,
    )

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def make_label_lookup(class_names: List[str]) -> Dict[str, int]:
    """Create mapping from class label string to integer ID."""
    return {name: i for i, name in enumerate(class_names)}


# -----------------------------
# tf.data pipeline
# -----------------------------
def decode_and_resize(image_path: tf.Tensor, image_size: Tuple[int, int]) -> tf.Tensor:
    """Read image from path, decode, resize, and normalize to [0, 1]."""
    image = tf.io.read_file(image_path)
    image = tf.image.decode_image(image, channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32) / 255.0
    return image


def build_dataset(
    image_paths: List[str],
    labels: List[str],
    label_to_id: Dict[str, int],
    config: Config,
    training: bool,
) -> tf.data.Dataset:
    """Build a tf.data dataset from file paths and labels."""
    y_ids = [label_to_id[label] for label in labels]

    ds = tf.data.Dataset.from_tensor_slices((image_paths, y_ids))

    if training:
        ds = ds.shuffle(buffer_size=len(image_paths), seed=config.seed)

    def _parse(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        img = decode_and_resize(path, config.image_size)
        label_one_hot = tf.one_hot(label, depth=len(label_to_id))
        return img, label_one_hot

    ds = ds.map(_parse, num_parallel_calls=tf.data.AUTOTUNE)

    if training and config.use_augmentation:
        aug = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.08),
                tf.keras.layers.RandomContrast(0.1),
                tf.keras.layers.RandomBrightness(0.1),
            ],
            name="augmentation",
        )

        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# -----------------------------
# Model creation
# -----------------------------
def build_model(num_classes: int, config: Config) -> tf.keras.Model:
    """Create transfer-learning model with MobileNetV2 backbone."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(config.image_size[0], config.image_size[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze backbone for fast, stable training

    inputs = tf.keras.Input(shape=(config.image_size[0], config.image_size[1], 3))

    # MobileNetV2 preprocessing expects [0,255]-scaled images transformed internally.
    # Since our pipeline already normalizes to [0,1], scale back to [0,255] here.
    x = tf.keras.layers.Lambda(lambda z: z * 255.0)(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="solar_fault_mobilenetv2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )

    return model


# -----------------------------
# Training and evaluation
# -----------------------------
def train_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int,
) -> tf.keras.callbacks.History:
    """Train model and return history."""
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        )
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    return history


def plot_training_curves(history: tf.keras.callbacks.History) -> None:
    """Plot train/validation accuracy and loss curves."""
    hist = history.history

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(hist.get("loss", []), label="Train Loss")
    axes[0].plot(hist.get("val_loss", []), label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(hist.get("accuracy", []), label="Train Accuracy")
    axes[1].plot(hist.get("val_accuracy", []), label="Val Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def evaluate_with_confusion_matrix(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    class_names: List[str],
) -> None:
    """Evaluate model and print classification details + confusion matrix."""
    results = model.evaluate(test_ds, verbose=0)
    metric_names = model.metrics_names
    print("\n=== Test Metrics ===")
    for name, value in zip(metric_names, results):
        print(f"{name}: {value:.4f}")

    y_true = []
    y_pred = []

    for x_batch, y_batch in test_ds:
        preds = model.predict(x_batch, verbose=0)
        y_true.extend(np.argmax(y_batch.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    # Print numbers in each cell
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.show()


# -----------------------------
# Inference + reporting
# -----------------------------
def generate_fault_report(class_name: str, confidence: float) -> Dict[str, str]:
    """Generate user-friendly fault report from predicted class."""
    normalized = standardize_label(class_name)
    severity = FAULT_SEVERITY.get(normalized, "Medium")

    report = {
        "Fault Type": class_name,
        "Confidence": f"{confidence * 100:.2f}%",
        "Severity": severity,
        "Panel Status": panel_status_from_severity(severity),
        "Recommendation": recommendation_from_severity(severity),
    }
    return report


def predict_single_image(
    model: tf.keras.Model,
    image_path: str,
    class_names: List[str],
    image_size: Tuple[int, int],
    show_plot: bool = True,
) -> Dict[str, str]:
    """Predict fault class for one image and return structured report."""
    image = decode_and_resize(tf.constant(image_path), image_size)
    image_batch = tf.expand_dims(image, axis=0)

    probs = model.predict(image_batch, verbose=0)[0]
    pred_id = int(np.argmax(probs))
    confidence = float(probs[pred_id])
    pred_class = class_names[pred_id]

    report = generate_fault_report(pred_class, confidence)

    if show_plot:
        plt.figure(figsize=(5, 5))
        plt.imshow(image.numpy())
        plt.axis("off")
        plt.title(f"Prediction: {pred_class} ({confidence * 100:.2f}%)")
        plt.show()

    return report


def print_report(report: Dict[str, str]) -> None:
    """Print fault report in clear format."""
    print("\n=== Solar Panel Fault Detection Report ===")
    print(f"Fault Type:      {report['Fault Type']}")
    print(f"Confidence:      {report['Confidence']}")
    print(f"Severity:        {report['Severity']}")
    print(f"Panel Status:    {report['Panel Status']}")
    print(f"Recommendation:  {report['Recommendation']}")


# -----------------------------
# Optional: Grad-CAM
# -----------------------------
def make_gradcam_heatmap(
    model: tf.keras.Model,
    image_tensor: tf.Tensor,
    last_conv_layer_name: str | None = None,
) -> np.ndarray:
    """Create Grad-CAM heatmap for a single preprocessed image tensor (H, W, C)."""
    if last_conv_layer_name is None:
        # Choose the last convolutional layer in the model automatically.
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                last_conv_layer_name = layer.name
                break

    if last_conv_layer_name is None:
        raise ValueError("Could not find a Conv2D layer for Grad-CAM.")

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output],
    )

    image_batch = tf.expand_dims(image_tensor, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(image_batch)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def plot_gradcam_overlay(image_path: str, heatmap: np.ndarray, alpha: float = 0.35) -> None:
    """Overlay Grad-CAM heatmap on the input image."""
    image = tf.keras.utils.load_img(image_path)
    image = tf.keras.utils.img_to_array(image).astype(np.uint8)

    heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], (image.shape[0], image.shape[1])).numpy()
    heatmap_resized = np.squeeze(heatmap_resized)

    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.imshow(heatmap_resized, cmap="jet", alpha=alpha)
    plt.axis("off")
    plt.title("Grad-CAM Defect Highlight")
    plt.show()


# -----------------------------
# Main workflow (Colab-friendly)
# -----------------------------
def run_training_pipeline(dataset_dir: str, model_save_path: str = "solar_fault_model.keras") -> None:
    """Full training + evaluation + optional inference workflow."""
    config = Config()
    set_seed(config.seed)

    # 1) Load and split data
    filepaths, labels, class_names = collect_image_paths(dataset_dir)
    print(f"Total images: {len(filepaths)}")
    print(f"Classes: {class_names}")

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split_dataset(
        filepaths,
        labels,
        test_size=config.test_size,
        val_size=config.val_size,
        seed=config.seed,
    )

    print(f"Train: {len(x_train)} | Val: {len(x_val)} | Test: {len(x_test)}")

    label_to_id = make_label_lookup(class_names)

    # 2) Build tf.data datasets
    train_ds = build_dataset(x_train, y_train, label_to_id, config, training=True)
    val_ds = build_dataset(x_val, y_val, label_to_id, config, training=False)
    test_ds = build_dataset(x_test, y_test, label_to_id, config, training=False)

    # 3) Create and train model
    model = build_model(num_classes=len(class_names), config=config)
    model.summary()

    history = train_model(model, train_ds, val_ds, epochs=config.epochs)

    # 4) Plot training curves
    plot_training_curves(history)

    # 5) Evaluate and plot confusion matrix
    evaluate_with_confusion_matrix(model, test_ds, class_names)

    # 6) Save trained model
    model.save(model_save_path)
    print(f"\nModel saved to: {model_save_path}")

    # 7) Interactive inference on a new image
    print("\nYou can now test a new solar panel image.")
    test_image_path = input("Enter path to a test image (or press Enter to skip): ").strip()

    if test_image_path:
        if not os.path.exists(test_image_path):
            print(f"Image not found: {test_image_path}")
            return

        report = predict_single_image(model, test_image_path, class_names, config.image_size, show_plot=True)
        print_report(report)

        # Optional Grad-CAM
        use_gradcam = input("Show Grad-CAM heatmap? (y/n): ").strip().lower()
        if use_gradcam == "y":
            img = decode_and_resize(tf.constant(test_image_path), config.image_size)
            try:
                heatmap = make_gradcam_heatmap(model, img)
                plot_gradcam_overlay(test_image_path, heatmap)
            except Exception as e:
                print(f"Grad-CAM could not be generated: {e}")


if __name__ == "__main__":
    print("Solar Panel Fault Detection (MobileNetV2)")
    print("Tip for Colab: dataset should be organized as dataset_root/class_name/*.jpg")

    dataset_dir_input = input("Enter dataset directory path: ").strip()
    if not dataset_dir_input:
        raise ValueError("Dataset directory path cannot be empty.")

    save_path_input = input("Enter model save path (default: solar_fault_model.keras): ").strip()
    save_path_input = save_path_input or "solar_fault_model.keras"

    run_training_pipeline(dataset_dir_input, model_save_path=save_path_input)
