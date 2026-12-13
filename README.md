<p align="center">
  <img src="assets/banner.jpg" alt="Handwritten Digit Recognition (MNIST CNN) Banner" width="100%" />
</p>

<h1 align="center">Handwritten Digit Recognition (MNIST CNN)</h1>

<p align="center">
  A PyTorch-based Convolutional Neural Network (<code>DigitCNN</code>) for classifying handwritten digits (<code>0</code>–<code>9</code>) from the MNIST dataset, with training-time augmentation, best-checkpoint selection, and custom image inference.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Dataset-MNIST%20CSV-green" alt="MNIST" />
  <img src="https://img.shields.io/badge/Environment-Colab%20T4%20%7C%20Jupyter-F9AB00?logo=googlecolab&logoColor=white" alt="Colab/Jupyter" />
</p>

---

## Overview

This repository implements an end-to-end **Handwritten Digit Recognition** pipeline using a compact 2-block Convolutional Neural Network (`DigitCNN`) built with **PyTorch**. Designed for Google Colab (NVIDIA T4 GPU) and local Jupyter environments, it ingests MNIST CSV files, validates data integrity, applies light affine augmentation during training, selects the best model checkpoint over 5 epochs, evaluates performance with confusion matrices and error analysis, and supports single-digit prediction on custom uploaded images.

For a detailed layer-by-layer breakdown and system design, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Key Features

- **Data Validation & Reproducibility**: Validates CSV schema (785 columns, `label` in `0–9`, no nulls) and fixes `SEED = 42` across `random`, `numpy`, and `torch`.
- **Training-Time Augmentation**: Uses `torchvision.transforms.RandomAffine` (rotations ±10°, translations ±8%, scaling 0.90–1.10) on the training set only.
- **Best-Checkpoint Selection**: Trains for a fixed `5` epochs and saves/restores the checkpoint with the lowest validation loss.
- **Comprehensive Evaluation**: Generates training/validation loss & accuracy curves, `classification_report`, `ConfusionMatrixDisplay`, and misclassified sample grids.
- **Custom Image Inference**: Includes `prepare_single_digit()` using `Pillow` to preprocess user-uploaded digit images (grayscale, autocontrast, auto-invert, 20×20 fit centered on a 28×28 canvas).

---

## Model Used (`DigitCNN`)

The project uses a custom 2-block Convolutional Neural Network (**`DigitCNN`**, **421,642** trainable parameters) built with PyTorch:

| Block | Layers | Output Shape |
| :--- | :--- | :--- |
| **Feature Extractor** | `Conv2d(1, 32, 3×3, padding=1)` → `ReLU` → `MaxPool2d(2)` | `(B, 32, 14, 14)` |
| **Feature Extractor** | `Conv2d(32, 64, 3×3, padding=1)` → `ReLU` → `MaxPool2d(2)` | `(B, 64, 7, 7)` |
| **Classifier Head** | `Flatten()` → `Linear(3136, 128)` → `ReLU` → `Dropout(0.3)` → `Linear(128, 10)` | `(B, 10)` |

- **Saved Weights**: `models/handwritten_digit_cnn.pth` (and `mnist_digit_cnn.pth` exported with `model_state_dict`, `classes`, and `input_shape`).

---

## Tech Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Deep Learning** | PyTorch (`torch`, `nn`, `optim`), Torchvision | `DigitCNN` model, `RandomAffine` augmentation, training & checkpointing |
| **Data Processing** | Pandas, NumPy | CSV ingestion, schema validation, normalization, and array reshaping |
| **Evaluation & Splitting** | Scikit-learn | Stratified 90/10 split, `classification_report`, `confusion_matrix` |
| **Image Preprocessing** | Pillow (`PIL`) | Custom single-digit image preprocessing for inference |
| **Visualization** | Matplotlib | Training curves, confusion matrix, and error inspection plots |

---

## Pipeline

```mermaid
flowchart LR
    A["MNIST CSVs"] --> B["Validate & Normalize (/255.0)"]
    B --> C["Stratified Split (90/10)"]
    C --> D["DigitDataset + RandomAffine (Train Only)"]
    D --> E["DigitCNN (5 Epochs, Best Val Loss)"]
    E --> F["Test Eval, Confusion Matrix & Error Analysis"]
    E --> G["Custom Image Inference & Model Export (.pth)"]
```

1. **Data Ingestion & Validation**: Loads `mnist_train.csv` and `mnist_test.csv`, verifying 785 columns (`label` + 784 pixels), no missing values, and valid `0–9` labels.
2. **Preprocessing & Splitting**: Normalizes pixels to `[0.0, 1.0]`, reshapes to `(N, 1, 28, 28)`, and performs a stratified 90/10 train/validation split (`SEED = 42`).
3. **Augmentation & Training**: Applies `RandomAffine` to training data only and trains `DigitCNN` for `5` epochs (`Adam`, `lr=0.001`, `CrossEntropyLoss`), saving the best validation-loss checkpoint.
4. **Evaluation & Error Analysis**: Evaluates the best checkpoint on the untouched test set with `classification_report`, `ConfusionMatrixDisplay`, and misclassified image plots.
5. **Custom Inference & Export**: Preprocesses custom uploaded digit images via `prepare_single_digit()` and exports the model dictionary (`model_state_dict`, `classes`, `input_shape`).

---

## Project Structure

```text
Handwritten-Digit-Recognition/
│
├── assets/
│   └── banner.jpg                              # Repository header banner
│
├── dataset/
│   ├── mnist_train.csv                         # MNIST training dataset
│   └── mnist_test.csv                          # MNIST test dataset
│
├── models/
│   └── handwritten_digit_cnn.pth               # Saved PyTorch model weights
│
├── notebooks/
│   └── MNIST_Recognition_T4_Improved.ipynb     # Main Google Colab / Jupyter notebook
│
├── requirements.txt                            # Python dependencies
├── ARCHITECTURE.md                             # Detailed system & model architecture
└── README.md                                   # Project documentation
```

---

## Requirements & Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/<your-username>/Handwritten-Digit-Recognition.git
   cd Handwritten-Digit-Recognition
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

- **Google Colab (Recommended)**:
  1. Upload `notebooks/MNIST_Recognition_T4_Improved.ipynb` to Google Colab.
  2. Enable GPU acceleration (`Runtime` → `Change runtime type` → `T4 GPU`).
  3. Run the upload cell and select `dataset/mnist_train.csv` and `dataset/mnist_test.csv`, then execute the remaining cells.
- **Local Jupyter**:
  1. Open `notebooks/MNIST_Recognition_T4_Improved.ipynb` in JupyterLab, Jupyter Notebook, or VS Code.
  2. Update the CSV paths in the data-loading cell to `../dataset/mnist_train.csv` and `../dataset/mnist_test.csv` (skipping the Colab `files.upload()` cell).
  3. Run the notebook cells sequentially.
