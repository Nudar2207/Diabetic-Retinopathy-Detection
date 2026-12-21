# Diabetic Retinopathy Detection Using Deep Learning

## Project Overview

Diabetic Retinopathy (DR) is an eye disease caused by complications of diabetes that can lead to vision impairment and blindness if not detected early.

This project develops a deep learning model to classify retinal fundus images into five levels of diabetic retinopathy severity using **EfficientNetB0 transfer learning**.

The model is trained and evaluated using the APTOS 2019 Blindness Detection dataset.

## Objectives

- Develop a deep learning model for diabetic retinopathy classification.
- Perform exploratory data analysis on retinal image data.
- Apply image preprocessing and class imbalance handling.
- Implement transfer learning using EfficientNetB0.
- Evaluate model performance using classification metrics and Quadratic Weighted Kappa (QWK).

## Dataset

**Dataset:** APTOS 2019 Blindness Detection

**Source:** [Kaggle Competition Dataset](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data)

The dataset contains retinal fundus images labelled according to five severity levels.

| Class | Diagnosis |
|---|---|
| 0 | No Diabetic Retinopathy |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative Diabetic Retinopathy |

### Dataset Distribution

| Diagnosis | Number of Images |
|---|---:|
| No DR | 1,805 |
| Mild | 370 |
| Moderate | 999 |
| Severe | 193 |
| Proliferative DR | 295 |
| **Total** | **3,662** |

The labelled training dataset contains 3,662 images. An 80:20 stratified split was used to create training and validation sets.

- Training images: 2,929
- Validation images: 733

**Note:** The original dataset and retinal images are not included in this repository. Users must obtain the dataset directly from Kaggle and comply with its competition rules and terms of use.

## Technologies Used

- Python
- TensorFlow
- Keras
- EfficientNetB0
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab
- Kaggle API

## Methodology

### 1. Exploratory Data Analysis

- Loaded the training labels and examined the dataset structure.
- Analysed the distribution of diabetic retinopathy classes.
- Visualised sample retinal fundus images.
- Identified class imbalance in the dataset.

### 2. Data Preprocessing

- Resized retinal images to 224 × 224 pixels.
- Converted images into RGB format.
- Divided the labelled dataset into training and validation sets using stratified sampling.
- Applied batching, shuffling and prefetching.
- Calculated class weights to address class imbalance.

### 3. Model Development

**EfficientNetB0 Transfer Learning**

A pretrained EfficientNetB0 model with ImageNet weights was used as the feature extraction backbone.

The original classification head was replaced with:

- Global Average Pooling 2D
- Dropout layer (0.3)
- Dense layer with five output units
- Softmax activation

The pretrained base model was frozen during training.

### 4. Model Training

The model was trained using the following configuration:

| Parameter | Configuration |
|---|---|
| Model | EfficientNetB0 |
| Input Image Size | 224 × 224 |
| Batch Size | 16 |
| Optimizer | Adam |
| Initial Learning Rate | 0.001 |
| Loss Function | Sparse Categorical Crossentropy |
| Maximum Epochs | 10 |
| Early Stopping | Enabled |
| Learning Rate Reduction | Enabled |
| Model Checkpoint | Enabled |

Training stopped after seven epochs through early stopping. The best validation loss was achieved at epoch 4.

## Model Evaluation

The model was evaluated using validation accuracy, precision, recall, F1-score, confusion matrix and Quadratic Weighted Kappa.

### Overall Performance

| Metric | Result |
|---|---:|
| Validation Accuracy | 73.67% |
| Best Validation Loss | 0.6866 |
| Quadratic Weighted Kappa | 0.8096 |
| Macro F1-Score | 0.57 |
| Weighted F1-Score | 0.74 |

### Class-wise Performance

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| No DR | 0.96 | 0.94 | 0.95 |
| Mild | 0.39 | 0.68 | 0.49 |
| Moderate | 0.72 | 0.57 | 0.64 |
| Severe | 0.41 | 0.36 | 0.38 |
| Proliferative DR | 0.38 | 0.37 | 0.38 |

### Results Interpretation

The model achieved 73.67% validation accuracy and a Quadratic Weighted Kappa score of 0.8096.

It performed particularly well in identifying images with no diabetic retinopathy. Performance across the more severe and less represented classes was comparatively lower, indicating challenges associated with class imbalance and distinguishing between severity levels.

## Key Features

- Retinal image preprocessing and visualisation.
- Five-class diabetic retinopathy classification.
- EfficientNetB0 transfer learning.
- Class weighting to address imbalanced data.
- Early stopping and learning rate reduction.
- Model evaluation using multiple classification metrics.
- Individual image prediction with confidence scores.

## Project Files

| File | Description |
|---|---|
| `diabetic_retinopathy_detection.ipynb` | Complete project notebook containing data analysis, preprocessing, model training and evaluation |
| `README.md` | Project documentation |
| `diabetic_retinopathy_model.keras` | Saved trained model, if distributed separately |
| `best_retinopathy_model.keras` | Best model checkpoint, if distributed separately |
| `training_history.csv` | Training and validation history |

## How to Run the Project

1. Clone this repository:

   ```bash
   git clone https://github.com/Nudar2207/Diabetic-Retinopathy-Detection.git
   ```

2. Open the notebook in Google Colab or Jupyter Notebook.

3. Download the APTOS 2019 dataset directly from Kaggle, subject to its terms.

4. Configure Kaggle API authentication.

5. Update the dataset paths in the notebook if necessary.

6. Run the notebook cells sequentially to perform preprocessing, training and evaluation.

## Limitations

- The dataset contains an imbalanced distribution of severity classes.
- Classification performance is lower for some less represented classes.
- The model has been evaluated on a validation split from the same dataset.
- Further testing on independent datasets is required to assess generalisation.

**Important:** This project is developed for academic and educational purposes. It is not a clinically validated diagnostic system and should not be used as a substitute for professional medical examination.

## Future Scope

- Explore fine-tuning of pretrained model layers.
- Improve performance on minority classes.
- Experiment with advanced image augmentation techniques.
- Evaluate performance on independent retinal image datasets.
- Develop a user-friendly interface for image-based predictions.

## Conclusion

This project demonstrates the application of deep learning and transfer learning for automated diabetic retinopathy severity classification.

Using EfficientNetB0, the model achieved 73.67% validation accuracy and a Quadratic Weighted Kappa score of 0.8096. The results demonstrate the potential of deep learning for retinal image analysis while highlighting the need for further improvements in minority-class classification and model generalisation.

---

**Developed as an academic Data Science and Deep Learning project.**
