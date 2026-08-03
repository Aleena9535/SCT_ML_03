# 🐱🐶 Cat vs Dog Image Classification using SVM

## 📌 Overview

This project implements a **Cat vs Dog Image Classification System** using a **Support Vector Machine (SVM)** algorithm with **HOG (Histogram of Oriented Gradients) feature extraction**.

The model processes images, extracts important features, trains an SVM classifier, and predicts whether an input image is a **Cat** or **Dog**.

This project demonstrates the complete Machine Learning workflow:
- Data preprocessing
- Feature extraction
- Model training
- Model evaluation
- Image prediction


## 🚀 Features

- Image loading and preprocessing
- Image resizing and grayscale conversion
- HOG feature extraction
- SVM model training
- Accuracy evaluation
- Classification report generation
- Confusion matrix visualization
- Trained model saving
- Custom image prediction
- Prediction confidence score


## 🛠️ Technologies Used

- Python
- OpenCV
- NumPy
- Scikit-image
- Scikit-learn
- Matplotlib
- Joblib


## 📂 Project Structure

```

Cat_Dog_SVM_Project
│
├── svm_cat_dog.py
├── requirements.txt
├── README.md
├── svm_model.pkl
├── scaler.pkl
│
└── graphs
└── confusion_matrix.png

````


## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/BoyinaSravya/SCT_ML_3.git
````

Install required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ How to Run

Run the project:

```bash
python svm_cat_dog.py
```

After training, choose:

```
1. Test an Image
2. Exit
```

Upload an image and the model will display:

```
Prediction: Cat/Dog
Confidence: %
```

## 📊 Model Performance

Model:

```
Support Vector Machine (SVM)
```

Feature Extraction:

```
HOG (Histogram of Oriented Gradients)
```

Accuracy:

```
73.83%
```

## 📈 Evaluation Metrics

The model is evaluated using:

* Accuracy Score
* Precision
* Recall
* F1 Score
* Confusion Matrix

Confusion Matrix Example:

```
[[226  74]
 [ 83 217]]
```

## 📁 Dataset

Dataset used:

**Kaggle Cats and Dogs Dataset**

The dataset is not included in this repository because of its large size.

Dataset folder structure:

```
PetImages
│
├── Cat
└── Dog
```

## 🎯 Objective

The objective of this project is to build an image classification model using traditional Machine Learning techniques and understand the process of image preprocessing, feature extraction, training, and prediction.



```
Developed by Sravya Boyina as part of the SkillCraft Technology Internship
