## Dogs vs Cats Image Classification

Binary image classification is a foundational computer vision problem. This project applies transfer learning to classify 25,000 images of cats and dogs from the Kaggle Dogs vs. Cats Redux competition, demonstrating how a pre-trained deep learning model can be fine-tuned to achieve near-perfect accuracy with limited task-specific training.

---

## Problem Statement

Given a large dataset of labeled cat and dog images, build a model that generalizes well to unseen test images and produces calibrated probability predictions suitable for Kaggle's log-loss evaluation metric.

---

## Scope of Work

- Set up a data pipeline for 25,000 training images and 12,500 test images from Kaggle
- Apply data augmentation to improve generalization (flipping, zoom, rotation, brightness)
- Implement a two-phase transfer learning strategy: frozen base training followed by full fine-tuning
- Compare EfficientNetB7 against alternatives (VGG16, ResNet50) and select the best architecture
- Generate and submit predictions to the Kaggle competition

---

## How I Achieved It

Images were extracted from zip archives and loaded using Keras `ImageDataGenerator`. The training set was split 90/10 into training and validation with stratification. All images were resized to 224x224 pixels and normalized to [0, 1].

EfficientNetB7 pretrained on ImageNet was used as the backbone with the top classification layers removed. A Global Average Pooling layer, a 0.5 Dropout layer, and a sigmoid output were added for binary classification.

Training proceeded in two phases. In Phase 1, base model layers were frozen and only the custom head was trained for 10 epochs using the Adam optimizer. In Phase 2, all layers were unfrozen and the entire network was fine-tuned with a reduced learning rate of 1e-5 for 5 additional epochs. `EarlyStopping` and `ReduceLROnPlateau` callbacks were used throughout.

---

## Technical Stack

- Language: Python
- Libraries: TensorFlow/Keras, pandas, numpy
- Architecture: EfficientNetB7 (pretrained on ImageNet)
- Platform: Kaggle (GPU: Tesla P100-PCIE-16GB)
- Dataset: Kaggle Dogs vs. Cats Redux — 25,000 labeled training images

---

## Results

| Phase             | Training Accuracy | Validation Accuracy | Validation Loss |
|-------------------|-------------------|---------------------|-----------------|
| Phase 1 (frozen)  | ~50%              | 58.92%              | —               |
| Phase 2 (fine-tuned) | 99.43%         | 99.16%              | 0.0342          |

The fine-tuned EfficientNetB7 achieved 99.16% validation accuracy. The Kaggle leaderboard screenshot is included in this folder. Phase 1 showed minimal learning with frozen weights, but fine-tuning produced a dramatic performance jump — validating the two-phase strategy.
