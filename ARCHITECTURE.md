# Architecture Documentation — Handwritten Digit Recognition (MNIST CNN)

## 1. System Overview

This project implements an end-to-end **Handwritten Digit Recognition** pipeline using a Convolutional Neural Network (`DigitCNN`) built with **PyTorch**. The system ingests the MNIST dataset in CSV format, preprocesses and splits the data into training, validation, and test sets, trains the CNN on GPU/CPU, evaluates classification accuracy, visualizes training metrics and sample predictions, and exports the trained model weights.

```mermaid
flowchart TD
    A["MNIST CSV Files (mnist_train.csv, mnist_test.csv)"] --> B["Data Loading (pandas)"]
    B --> C["Preprocessing (Normalize / 255.0, Reshape 1x28x28)"]
    C --> D["Stratified Train/Val Split (90% / 10%)"]
    D --> E["PyTorch DataLoaders (batch_size=128)"]
    E --> F["DigitCNN Model Training (Adam, CrossEntropyLoss, 5 Epochs)"]
    F --> G["Validation & Test Evaluation"]
    G --> H["Metrics & Sample Prediction Plots (matplotlib)"]
    F --> I["Model Serialization (handwritten_digit_cnn.pth)"]
```

---

## 2. Project Structure

```text
Handwritten-Digit-Recognition/
├── assets/
│   └── banner.jpg                              # Repository header banner
├── dataset/
│   ├── mnist_train.csv                         # MNIST training dataset (785 columns: label + 784 pixels)
│   └── mnist_test.csv                          # MNIST test dataset (785 columns: label + 784 pixels)
├── models/
│   └── handwritten_digit_cnn.pth               # Saved PyTorch model weights
├── notebooks/
│   └── MNIST_Recognition_T4_Improved.ipynb     # Main Colab/Jupyter notebook with full pipeline
├── requirements.txt                            # Python dependencies
├── ARCHITECTURE.md                             # System and model architecture documentation
└── README.md                                   # Project overview and setup instructions
```

---

## 3. Data Pipeline

### 3.1 Data Ingestion
- **Source**: `mnist_train.csv` and `mnist_test.csv` (loaded via `pandas.read_csv`, with optional `kagglehub` dataset loading for `oddrationale/mnist-in-csv`).
- **Schema**: Each row contains `label` (digit `0`–`9`) and 784 pixel columns (`1x1` through `28x28`).

### 3.2 Preprocessing
1. **Feature/Target Separation**: Drops the `label` column to form feature arrays `X` and `X_test`, and extracts `y` and `y_test`.
2. **Normalization**: Casts pixel values to `float32` and scales them from `[0, 255]` to `[0.0, 1.0]`.
3. **Reshaping**: Reshapes flat 784-element vectors into 4D image tensors of shape `(N, 1, 28, 28)` (batch, channels, height, width).
4. **Tensor Conversion**: Converts arrays to `torch.Tensor` (`float32` for images, `torch.long` for labels).
5. **Train/Validation Split**: Uses `sklearn.model_selection.train_test_split` with `test_size=0.1`, `random_state=42`, and `stratify=y` to preserve class distribution.

### 3.3 DataLoaders
- Wraps tensors in `TensorDataset` for training, validation, and testing.
- Uses `torch.utils.data.DataLoader` with `batch_size=128`, `pin_memory=True`, and `shuffle=True` for the training loader.

---

## 4. Model Architecture (`DigitCNN`)

`DigitCNN` is a custom `nn.Module` composed of a convolutional feature extractor (`self.features`) and a fully connected classification head (`self.classifier`).

### 4.1 Layer-by-Layer Specification

| Stage | Layer | Configuration | Output Shape |
| :--- | :--- | :--- | :--- |
| **Input** | Image Tensor | Grayscale 28×28 | `(B, 1, 28, 28)` |
| **Features 1** | `nn.Conv2d` | `in=1, out=32, kernel=3, padding=1` | `(B, 32, 28, 28)` |
| | `nn.ReLU` | Activation | `(B, 32, 28, 28)` |
| | `nn.MaxPool2d` | `kernel=2` | `(B, 32, 14, 14)` |
| **Features 2** | `nn.Conv2d` | `in=32, out=64, kernel=3, padding=1` | `(B, 64, 14, 14)` |
| | `nn.ReLU` | Activation | `(B, 64, 14, 14)` |
| | `nn.MaxPool2d` | `kernel=2` | `(B, 64, 7, 7)` |
| **Classifier** | `nn.Flatten` | Flatten spatial dims | `(B, 3136)` |
| | `nn.Linear` | `3136 -> 128` | `(B, 128)` |
| | `nn.ReLU` | Activation | `(B, 128)` |
| | `nn.Dropout` | `p=0.3` | `(B, 128)` |
| | `nn.Linear` | `128 -> 10` | `(B, 10)` |

---

## 5. Training, Evaluation & Persistence

- **Reproducibility**: `SEED = 42` fixed across `random`, `numpy`, and `torch` (CPU and CUDA).
- **Augmentation**: `torchvision.transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.90, 1.10), interpolation=InterpolationMode.BILINEAR, fill=0)` applied to training `DigitDataset` only.
- **Device**: Automatically selects `cuda` (e.g., Colab T4) if available, otherwise falls back to `cpu`.
- **Loss & Optimizer**: `nn.CrossEntropyLoss()` with `optim.Adam(model.parameters(), lr=0.001)`.
- **Training & Checkpointing**: Runs for `EPOCHS = 5`, tracking train/validation loss and accuracy, and saves the best validation-loss checkpoint (`/content/best_mnist_cnn.pth`).
- **Evaluation & Diagnostics**: Evaluates the best checkpoint on `test_loader`, generating `classification_report`, `ConfusionMatrixDisplay`, training curves, and misclassified sample grids.
- **Custom Inference & Export**: Preprocesses uploaded digit images via `prepare_single_digit()` (`PIL`) and exports a dictionary (`model_state_dict`, `classes`, `input_shape`) to `/content/mnist_digit_cnn.pth`.
