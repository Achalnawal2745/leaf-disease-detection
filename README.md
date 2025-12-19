# Leaf Disease Classification

This project implements and compares four different Convolutional Neural Network (CNN) architectures for the classification of plant diseases using the **New Plant Diseases Dataset**.

## Project Overview

The goal of this project is to accurately classify images of plant leaves into one of **38 distinct disease classes** (including healthy leaves) using deep learning and transfer learning techniques.

## Dataset

*   **Name:** `new-plant-diseases-dataset`
*   **Source:** [Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) (Downloaded via `kagglehub`)
*   **Structure:** The dataset is split into `train` and `valid` directories.
*   **Image Specifications:**
    *   **Resolution:** Resized to `(224, 224)` pixels.
    *   **Batch Size:** `32`
    *   **Label Mode:** Categorical (One-hot encoded).

## Implemented Models

This repository contains four Jupyter notebooks, each implementing a specific pre-trained CNN model via Transfer Learning:

1.  **ResNet50** (`resnet.ipynb`)
2.  **MobileNetV2** (`mobilenet.ipynb`)
3.  **DenseNet121** (`densenet.ipynb`)
4.  **VGG16** (`vgg16.ipynb`)

## Methodology

All four notebooks follow a consistent **Transfer Learning** pipeline to ensure comparable results:

1.  **Base Model Selection:** A pre-trained model (on ImageNet) is loaded with the top (classification) layers excluded (`include_top=False`).
2.  **Preprocessing:** Each model uses its specific preprocessing function (e.g., `preprocess_input`) to scale inputs correctly.
3.  **Freezing:** The weights of the pre-trained base model are **frozen** (`trainable = False`) to preserve the learned features.
4.  **Custom Classification Head:** A new classification head is added:
    *   `GlobalAveragePooling2D`
    *   `Dropout(0.2)` for regularization
    *   `Dense` output layer with softmax activation (for 38 classes)
5.  **Training:** The models are compiled with the **Adam** optimizer and trained for **10 Epochs** using categorical cross-entropy loss.

## Installation

To run these notebooks locally, you will need Python installed along with the following libraries:

```bash
pip install -r requirements.txt
```

**Key Dependencies:**
*   `tensorflow`
*   `matplotlib`
*   `numpy`
*   `kagglehub`

## Usage

1.  **Clone the repository** (if applicable) or download the notebooks.
2.  **Install dependencies** using the command above.
3.  **Run a notebook:** Open any of the `.ipynb` files (e.g., `resnet.ipynb`) in Jupyter Notebook, JupyterLab, or Visual Studio Code.
4.  **Execute Cells:** Run the cells sequentially to download the data, build the model, train it, and visualize the results.

Each notebook is self-contained and will automatically download the necessary dataset using `kagglehub` on the first run.
