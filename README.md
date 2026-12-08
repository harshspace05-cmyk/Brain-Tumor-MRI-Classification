# Brain Tumor MRI Classification using CNN

A custom Convolutional Neural Network (CNN) for classifying brain MRI images into four categories: **Glioma, Meningioma, Pituitary Tumor, and No Tumor.**

## Performance Overview

| Metric | Result |
|:---|---:|
| **Test Accuracy** | **88.75%** |
| Test Loss | 1.0775 |
| Macro Precision | 0.89 |
| Macro Recall | 0.89 |
| Macro F1-score | 0.8843 |
| Test Images | 1,600 |

## Confusion Matrix

### Raw Confusion Matrix

![Confusion Matrix](results/confusion_matrix.webp)

### Normalized Confusion Matrix

![Normalized Confusion Matrix](results/confusion_matrix_normalized.webp)

## Sample Predictions

The following visualization shows examples of correctly and incorrectly classified MRI images.

![Sample Test Predictions](results/sample_test_predictions.webp)

## Dataset

**Source:** [Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

**Author:** Masoud Nickparvar

| Dataset Split | Images |
|:---|---:|
| Training | 5,600 |
| Testing | 1,600 |
| Total | 7,200 |

**Classification Categories:**
- Glioma
- Meningioma
- No Tumor
- Pituitary

A 20% validation split was created from the training dataset.

## CNN Architecture

Custom CNN implemented using TensorFlow and Keras.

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
| Loss | Sparse Categorical Crossentropy |
| Batch Size | 32 |
| Maximum Epochs | 15 |
| Image Size | 128 × 128 |
| Random Seed | 42 |
| Checkpoint Selection | Minimum Validation Loss |

## Class-wise Performance

| Class | Precision | Recall | F1-score |
|:---|---:|---:|---:|
| Glioma | 0.93 | 0.72 | 0.82 |
| Meningioma | 0.87 | 0.85 | 0.86 |
| No Tumor | 0.84 | 1.00 | 0.92 |
| Pituitary | 0.92 | 0.97 | 0.95 |

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/harshspace05-cmyk/Brain-Tumor-MRI-Classification.git
cd Brain-Tumor-MRI-Classification
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### Training

Download the Kaggle dataset and arrange it into `Training/` and `Testing/` directories.

```bash
python train_v3.py
```

### Evaluation

Place the existing trained model checkpoint in the project root.

```bash
python evaluate_best.py
```

Evaluation outputs are saved in the `results/` directory.

## Repository Structure

```text
Brain-Tumor-MRI-Classification/
│
├── README.md
├── requirements.txt
├── .gitignore
├── train_v3.py
├── evaluate_best.py
│
└── results/
    ├── confusion_matrix.png
    ├── confusion_matrix_normalized.png
    ├── sample_test_predictions.png
    ├── confusion_matrix.csv
    ├── classification_report.txt
    ├── classification_report.json
    ├── test_metrics.json
    └── test_predictions.csv
```

## Observations and Limitations

- The model achieved 88.75% accuracy on the supplied test split.
- Pituitary and No Tumor showed comparatively strong recall.
- Glioma had a lower recall of 72.5%, indicating scope for further investigation.
- Evaluation was limited to the supplied dataset; independent external validation was not performed.
- Original epoch-wise training history was not saved, so training and validation curves are unavailable.

## Technologies Used

Python · TensorFlow · Keras · NumPy · Matplotlib · Scikit-learn

## Disclaimer

This is an educational machine-learning project and is not intended for clinical diagnosis or medical decision-making.
