<p align="center">
  <img src="assets/banner.jpg" alt="Handwritten Digit Recognition (MNIST CNN) Banner" width="100%" />
</p>

<h1 align="center">Handwritten Digit Recognition (MNIST CNN)</h1>

<p align="center">
  A PyTorch-based Convolutional Neural Network (<code>DigitCNN</code>) for classifying handwritten digits (<code>0</code>–<code>9</code>) from the MNIST dataset.
  
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Dataset-MNIST%20CSV-green" alt="MNIST" />
  <img src="https://img.shields.io/badge/Environment-Colab%20%7C%20Jupyter-F9AB00?logo=googlecolab&logoColor=white" alt="Colab/Jupyter" />
</p>

---

## Overview

This repository implements an end-to-end **Handwritten Digit Recognition** pipeline using a custom 2-block Convolutional Neural Network (`DigitCNN`) built with **PyTorch**. Starting from raw MNIST CSV files, the notebook handles data normalization, tensor reshaping, stratified train/validation splitting, GPU-accelerated training, test-set evaluation, metric visualization, and model weight serialization.
>[!TIP]
> For a detailed layer-by-layer breakdown and system design, see [ARCHITECTURE.md](ARCHITECTURE.md).

>[!NOTE]
> Dataset was available on Kaggle. Refer [oddrationale/mnist-in-csv@Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv)
---

## Key Features

- **End-to-End Deep Learning Pipeline**: Covers data ingestion, preprocessing, training, evaluation, and model export in a single reproducible notebook.
- **Custom `DigitCNN` Architecture**: Two convolutional feature-extraction blocks (`Conv2d` → `ReLU` → `MaxPool2d`) paired with a regularized fully connected classifier (`Dropout(0.3)`).
- **Stratified Data Splitting**: Uses a 90/10 stratified train/validation split (`random_state=42`) to maintain balanced digit distributions.
- **GPU & CPU Support**: Automatically detects CUDA-enabled GPUs (e.g., Google Colab T4) and falls back to CPU seamlessly.
- **Visual Diagnostics**: Plots training loss and validation accuracy curves alongside a 3×5 grid of test predictions vs. ground-truth labels.

---

## Tech Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Deep Learning** | PyTorch (`torch`, `nn`, `optim`) | Model definition, training loop, and `.pth` export |
| **Data Processing** | Pandas, NumPy | CSV ingestion, pixel normalization, and array reshaping |
| **Splitting** | Scikit-learn (`train_test_split`) | Stratified 90/10 train/validation split |
| **Visualization** | Matplotlib | Training/validation curves and sample prediction grids |
| **Dataset Access** | KaggleHub | Optional programmatic download of `oddrationale/mnist-in-csv` |

---

## Pipeline

```mermaid
flowchart LR
    A["MNIST CSVs"] --> B["Normalize (/255.0) & Reshape (1x28x28)"]
    B --> C["Stratified Split (90/10)"]
    C --> D["DataLoaders (batch=128)"]
    D --> E["DigitCNN Training (5 Epochs, Adam)"]
    E --> F["Test Evaluation & Plots"]
    E --> G["Save Weights (.pth)"]
```

1. **Data Ingestion**: Loads `mnist_train.csv` and `mnist_test.csv` (785 columns: `label` + 784 pixel values).
2. **Preprocessing**: Casts pixel values to `float32`, normalizes to `[0.0, 1.0]`, and reshapes into `(N, 1, 28, 28)` tensors.
3. **Training**: Trains `DigitCNN` for `5` epochs using `CrossEntropyLoss` and `Adam` (`lr=0.001`) with `batch_size=128`.
4. **Evaluation & Visualization**: Evaluates accuracy on the test set and plots loss/accuracy curves plus sample predictions.
5. **Model Export**: Saves the trained `state_dict` to `models/handwritten_digit_cnn.pth`.

---

## Project Structure

```text
Handwritten-Digit-Recognition/
│
├── assets/
│   └── banner.jpg                  # Repository header banner
│
├── dataset/
│   ├── mnist_train.csv             # MNIST training dataset
│   └── mnist_test.csv              # MNIST test dataset
│
├── models/
│   └── handwritten_digit_cnn.pth   # Saved PyTorch model weights
│
├── notebooks/
│   └── MNIST_Recognition.ipynb     # Main Jupyter / Google Colab notebook
│
├── requirements.txt                # Python dependencies
├── ARCHITECTURE.md                 # Detailed system & model architecture
└── README.md                       # Project documentation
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
  1. Upload `notebooks/MNIST_Recognition.ipynb` to Google Colab.
  2. Enable GPU acceleration (`Runtime` → `Change runtime type` → `T4 GPU`).
  3. Upload `dataset/mnist_train.csv` and `dataset/mnist_test.csv` (or run the `kagglehub` cell) and execute all cells.
- **Local Jupyter**:
  1. Open `notebooks/MNIST_Recognition.ipynb` in JupyterLab, Jupyter Notebook, or VS Code.
  2. Ensure the CSV paths point to `../dataset/mnist_train.csv` and `../dataset/mnist_test.csv`.
  3. Run the notebook cells sequentially.
