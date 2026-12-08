# Brain Tumor MRI Classification Using CNN

A custom Convolutional Neural Network (CNN) for classifying brain MRI images into four categories: **Glioma, Meningioma, Pituitary Tumor, and No Tumor.**

Developed using Python, TensorFlow and Keras as a deep-learning-based medical image classification project.

---

## 1. Benchmark Results

Evaluated on 1,600 held-out MRI images using the existing trained V3 CNN model.

| Metric | Test Result |
|:---|---:|
| **Test Accuracy** | **88.75%** |
| Test Loss | 1.0775 |
| Macro Precision | 0.89 |
| Macro Recall | 0.89 |
| Macro F1-score | 0.8843 |
| Correct Predictions | 1,420 / 1,600 |

### Class-wise Performance

| Class | Precision | Recall | F1-score |
|:---|---:|---:|---:|
| Glioma | 0.93 | 0.72 | 0.82 |
| Meningioma | 0.87 | 0.85 | 0.86 |
| No Tumor | 0.84 | 1.00 | 0.92 |
| Pituitary | 0.92 | 0.97 | 0.95 |

## 2. Model Evaluation

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.webp)

### Normalized Confusion Matrix

![Normalized Confusion Matrix](results/confusion_matrix_normalized.webp)

### Sample Predictions

Examples of correctly and incorrectly classified MRI images from the test dataset.

![Sample Predictions](results/sample_test_predictions.webp)

## 3. Dataset

**Source:** [Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

**Author:** Masoud Nickparvar

| Dataset Split | Images |
|:---|---:|
| Training | 5,600 |
| Testing | 1,600 |
| **Total** | **7,200** |

Four classification categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

A 20% validation split was created from the training directory. The supplied Testing directory was retained for final evaluation.

## 4. Methodology

The project follows the following workflow:

1. **Dataset Preparation:** Loading MRI images from the four class directories.
2. **Preprocessing:** Resizing images to 128 × 128 pixels and normalizing pixel intensities to [0, 1].
3. **CNN Development:** Implementing a custom convolutional neural network using TensorFlow and Keras.
4. **Model Training:** Training with Adam optimization and sparse categorical cross-entropy.
5. **Checkpoint Selection:** Saving the model with the lowest validation loss.
6. **Model Evaluation:** Evaluating the saved checkpoint on the held-out test dataset using classification metrics and confusion matrices.

## 5. CNN Architecture

A custom CNN consisting of three convolutional blocks followed by fully connected layers.

| Layer | Configuration |
|:---|:---|
| Input | 128 × 128 × 3 |
| Conv2D + MaxPooling | 32 filters |
| Conv2D + MaxPooling | 64 filters |
| Conv2D + MaxPooling | 128 filters |
| Flatten | Feature vector |
| Dense | 128 neurons, ReLU |
| Dropout | 0.5 |
| Output | 4 neurons, Softmax |

### Training Configuration

| Parameter | Value |
|:---|:---|
| Optimizer | Adam |
| Learning Rate | 0.0003 |
| Loss Function | Sparse Categorical Crossentropy |
| Batch Size | 32 |
| Maximum Epochs | 15 |
| Input Dimensions | 128 × 128 |
| Random Seed | 42 |
| Checkpoint Selection | Minimum Validation Loss |

## 6. Installation and Execution

### Clone the repository

```bash
git clone https://github.com/harshspace05-cmyk/Brain-Tumor-MRI-Classification.git
cd Brain-Tumor-MRI-Classification
```

### Create a virtual environment

```bash
python -m venv .venv
```

For Windows:

```powershell
.venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Dataset Preparation

Download the dataset from Kaggle and arrange it as follows:

```text
Training/
├── glioma/
├── meningioma/
├── notumor/
└── pituitary/

Testing/
├── glioma/
├── meningioma/
├── notumor/
└── pituitary/
```

**Note:** Before running `train_v3.py`, update the `dataset_path` variable near the beginning of the script to the location of your downloaded dataset.

### Train the CNN

```bash
python train_v3.py
```

The script saves the best checkpoint as `brain_tumor_best.keras`.

### Evaluate the Existing Model

Place the trained `brain_tumor_best.keras` checkpoint in the repository root.

```bash
python evaluate_best.py
```

The evaluation script loads the existing checkpoint without retraining and generates the test metrics, classification report, confusion matrices and individual predictions in the `results/` directory.

## 7. Repository Structure

```text
Brain-Tumor-MRI-Classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── train_v3.py
├── evaluate_best.py
│
└── results/
    ├── README.md
    ├── confusion_matrix.webp
    ├── confusion_matrix_normalized.webp
    ├── sample_test_predictions.webp
    ├── confusion_matrix.csv
    ├── classification_report.txt
    ├── classification_report.json
    ├── test_metrics.json
    └── test_predictions.csv
```

## 8. Evaluation Artifacts

| File | Description |
|:---|:---|
| `test_metrics.json` | Overall test performance |
| `classification_report.txt` | Class-wise precision, recall and F1-score |
| `classification_report.json` | Structured evaluation metrics |
| `confusion_matrix.csv` | Raw confusion matrix values |
| `test_predictions.csv` | Individual predictions and class probabilities |
| `confusion_matrix.webp` | Confusion matrix visualization |
| `confusion_matrix_normalized.webp` | Normalized confusion matrix |
| `sample_test_predictions.webp` | Sample correct and incorrect predictions |

## 9. Observations and Limitations

- The model achieved 88.75% accuracy on the supplied test dataset.
- Pituitary and No Tumor categories showed comparatively strong recall.
- Glioma classification showed a lower recall of 72%, indicating a higher proportion of missed glioma samples within this test set.
- Evaluation was limited to the supplied dataset; independent external validation was not performed.
- Original epoch-wise training history was not saved, so the original training and validation curves are unavailable.
- The model's performance does not establish clinical reliability or generalization to other MRI datasets.

## 10. Technologies Used

Python · TensorFlow · Keras · NumPy · Matplotlib · Scikit-learn

## Disclaimer

This project is an educational machine-learning experiment and is not intended for clinical diagnosis or medical decision-making.
