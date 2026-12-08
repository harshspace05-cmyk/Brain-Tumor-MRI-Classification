"""
Evaluate the already-trained V3 model and save all test-set results.
This script does NOT train or modify the model.

Expected layout:
repository/
    train_v3.py
    evaluate_best.py
    brain_tumor_best.keras
    Testing/
        glioma/
        meningioma/
        notumor/
        pituitary/

Run from the repository root:
    python evaluate_best.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "brain_tumor_best.keras"
TEST_DIR = ROOT / "Testing"
RESULTS_DIR = ROOT / "results"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32


def save_json(data, path: Path):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Testing directory not found: {TEST_DIR}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading existing model: {MODEL_PATH.name}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded. No training will be performed.")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )
    class_names = test_ds.class_names
    print("Class order:", class_names)

    test_ds = test_ds.map(
        lambda images, labels: (images / 255.0, labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    print("\nEvaluating existing model...")
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

    y_true = np.concatenate([labels.numpy() for _, labels in test_ds])
    y_prob = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)
    confidence = np.max(y_prob, axis=1)

    labels = list(range(len(class_names)))
    report_text = classification_report(
        y_true, y_pred, labels=labels,
        target_names=class_names, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=labels,
        target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    metrics = {
        "model_file": MODEL_PATH.name,
        "evaluation_split": "Testing",
        "number_of_test_images": int(len(y_true)),
        "class_names": class_names,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "accuracy_from_predictions": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "note": "Evaluation of the existing trained model; no training or fine-tuning performed."
    }

    save_json(metrics, RESULTS_DIR / "test_metrics.json")
    save_json(report_dict, RESULTS_DIR / "classification_report.json")
    (RESULTS_DIR / "classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )

    with (RESULTS_DIR / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["Actual / Predicted"] + class_names)
        for class_name, row in zip(class_names, cm):
            writer.writerow([class_name] + row.tolist())

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False
    )
    ax.set_title("Brain Tumor MRI - Existing V3 Model: Test Confusion Matrix")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm.astype(float), row_sums,
        out=np.zeros_like(cm, dtype=float), where=row_sums != 0
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm_norm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False
    )
    ax.set_title("Existing V3 Model - Normalized Test Confusion Matrix")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_normalized.png", dpi=300)
    plt.close(fig)

    with (RESULTS_DIR / "test_predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            ["image_index", "true_class", "predicted_class", "confidence", "correct"]
            + [f"probability_{name}" for name in class_names]
        )
        for i in range(len(y_true)):
            writer.writerow([
                i, class_names[int(y_true[i])], class_names[int(y_pred[i])],
                float(confidence[i]), bool(y_true[i] == y_pred[i])
            ] + [float(p) for p in y_prob[i]])

    image_batches = [images.numpy() for images, _ in test_ds]
    all_images = np.concatenate(image_batches, axis=0)
    incorrect = np.where(y_true != y_pred)[0][:6]
    correct = np.where(y_true == y_pred)[0][:6]
    selected = np.concatenate([incorrect, correct]).astype(int)

    if len(selected):
        ncols = 3
        nrows = int(np.ceil(len(selected) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
        axes = np.array(axes).reshape(-1)
        for ax in axes:
            ax.axis("off")
        for ax, idx in zip(axes, selected):
            ax.imshow(np.clip(all_images[idx], 0, 1))
            ax.set_title(
                f"Actual: {class_names[int(y_true[idx])]}\n"
                f"Predicted: {class_names[int(y_pred[idx])]}\n"
                f"Confidence: {confidence[idx] * 100:.2f}%\n"
                f"{'Correct' if y_true[idx] == y_pred[idx] else 'Incorrect'}"
            )
        fig.suptitle("Existing V3 Model - Sample Test Predictions")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "sample_test_predictions.png", dpi=300)
        plt.close(fig)

    print("\n========== EXISTING MODEL TEST RESULTS ==========")
    print(f"Test images: {len(y_true)}")
    print(f"Test loss: {test_loss:.6f}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print("\nClassification report:\n")
    print(report_text)
    print(f"\nSaved evaluation files to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
