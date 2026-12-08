# Brain Tumor MRI Classification Using a Custom CNN

Machine-learning project using a custom Convolutional Neural Network (CNN) to classify brain MRI images into four dataset categories: glioma, meningioma, no tumor, and pituitary.

> **Disclaimer:** This is an educational image-classification project, not a medical diagnostic tool. It must not be used for clinical decisions.

## Dataset

- **Source:** [Brain Tumor MRI Dataset – Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **Creator/uploader:** Masoud Nickparvar
- **Dataset size used:** 7,200 images (5,600 training and 1,600 testing, as organised in the project)
- **Classes:** glioma, meningioma, notumor, pituitary

The dataset is not included in this repository. Download it from Kaggle and place its `Training/` and `Testing/` folders beside the Python scripts. Check the dataset's licence and terms before reuse or redistribution.

## Model and training

The V3 implementation is provided in `train_v3.py`. Its configuration is:

- Input size: 128 × 128 RGB
- Batch size: 32
- Maximum epochs: 15
- Validation split: 20% of the training directory
- Random seed: 42
- Optimizer: Adam (learning rate 0.0003)
- Loss: sparse categorical cross-entropy
- Metric: accuracy
- Best checkpoint: selected using minimum validation loss

The custom CNN uses convolutional layers with 32, 64, and 128 filters, max pooling, a 128-unit dense layer, dropout (0.5), and a four-class softmax output.

The original `train_v3.py` was retained from the project. Its dataset path is configured as a local Windows path; update `dataset_path` in that script if you want to run training on another computer. Training is not required to run the evaluation script when the saved model is available.

## Evaluation of the saved V3 model

`evaluate_best.py` loads the existing `brain_tumor_best.keras` checkpoint and evaluates it on the `Testing/` folder. It does **not** train or fine-tune the model.

Run from the repository root:

```bash
python evaluate_best.py
```

The script saves test metrics, a classification report, confusion matrices, per-image predictions, and a sample prediction panel in `results/`.

## Reported test results

The existing V3 model was evaluated on 1,600 test images:

| Metric | Result |
| Test accuracy | 88.75% |
| Test loss | 1.0775 |
| Macro precision | 89.14% |
| Macro recall | 88.75% |
| Macro F1-score | 88.43% |

### Class-wise results

| Class | Precision | Recall | F1-score |
| Glioma | 0.93 | 0.72 | 0.82 |
| Meningioma | 0.87 | 0.85 | 0.86 |
| No tumor | 0.84 | 1.00 | 0.92 |
| Pituitary | 0.92 | 0.98 | 0.95 |

The confusion matrix and detailed classification report are in `results/`.

## Repository contents

- `train_v3.py` — original V3 CNN training script.
- `evaluate_best.py` — evaluation script for the existing saved model; saves evaluation outputs.
- `requirements.txt` — Python dependencies.
- `results/` — generated evaluation outputs and figures.

## Limitations

- Evaluation is based on the supplied dataset split; external validation was not performed.
- Performance differs across classes. Glioma recall (72.5%) is lower than the other class recalls.
- Original epoch-wise training history was not saved, so original training/validation learning curves are not included.
- The reported metrics do not establish clinical performance or generalisation to other datasets, scanners, or patient populations.
