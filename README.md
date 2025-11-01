# Produce Image Classification with Deep Learning

---

## Project Goal

This Jupyter Notebook (`cv.ipynb`) is dedicated to building and comparing several **Convolutional Neural Network (CNN)** models for **image classification** of various types of produce. The project explores a baseline CNN architecture and then leverages **Transfer Learning** with several pre-trained models to achieve high accuracy.

## Dataset

The model is trained on a custom dataset located in the `ninjacart_data` directory, which is split into `train` and `test` folders.

The classification task involves **4 distinct classes** of produce:
* `indian market`
* `onion`
* `potato`
* `tomato`

## Key Technologies and Dependencies

This project uses popular libraries for image processing and deep learning:
* **TensorFlow/Keras**
* **NumPy** and **Pandas**
* **Matplotlib** and **Seaborn** (for visualization)
* **OpenCV (`cv2`)**
* **Scikit-learn (`sklearn`)** (for metrics and class weighting)

## Modeling Approach

The notebook compares a custom **Baseline CNN** against several models using **Transfer Learning** by freezing the base model weights and attaching new classification layers (GlobalAveragePooling2D and Dense layers).

The following model architectures were explored:

1.  **Baseline CNN:** A simple, custom model built with `Conv2D` and `MaxPooling2D` layers.
2.  **MobileNetV2** (Transfer Learning)
3.  **ResNet152V2** (Transfer Learning)
4.  **VGG16** (Transfer Learning)
5.  **EfficientNetB7** (Transfer Learning)

### Key Techniques Used:
* **Class Weighting:** Applied class weights to the training process to address potential imbalance in the dataset.
* **Regularization:** Used a `Dropout(0.5)` layer in the final classification head to mitigate overfitting.
* **Callbacks:** Implemented `EarlyStopping` (patience=5) and `ModelCheckpoint` to save the best model weights during training.

---

## Results

The **MobileNetV2** model achieved the highest performance on the test set among the fully evaluated models, demonstrating the effectiveness of transfer learning for this task.

| Model | Test Accuracy | Macro Avg F1-Score |
| :--- | :--- | :--- |
| **Baseline CNN** | 0.83 | 0.82 |
| **MobileNetV2** | **0.94** | **0.93** |
| **VGG16** | 0.85 | 0.84 |
| **ResNet152V2** | 0.89 | 0.89 |

The notebook includes plots of the confusion matrices and TensorBoard logs for detailed analysis of the training process and model performance.