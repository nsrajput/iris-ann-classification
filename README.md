# Iris Flower Classification using ANN

This project implements an Artificial Neural Network for classifying Iris flowers into three species:

1. Setosa
2. Versicolor
3. Virginica

The model is trained using the classic Iris dataset available in Scikit-learn.

## Project Overview

The goal of this project is to build a beginner-friendly machine learning classification project using:

- Python
- TensorFlow/Keras
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Dataset

The Iris dataset contains 150 samples and 4 input features:

- Sepal length
- Sepal width
- Petal length
- Petal width

There are 3 output classes:

- Setosa
- Versicolor
- Virginica

## Project Structure

iris-ann-classification/
│
├── data/
│   └── iris_dataset.csv
│
├── models/
│   └── iris_ann_model.keras
│
├── results/
│   ├── accuracy_plot.png
│   ├── loss_plot.png
│   └── confusion_matrix.png
│
├── src/
│   ├── train_model.py
│   └── predict.py
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE

ANN Architecture

The Artificial Neural Network has the following structure:

Input Layer: 4 input features
Hidden Layer 1: 16 neurons, ReLU activation
Hidden Layer 2: 12 neurons, ReLU activation
Output Layer: 3 neurons, Softmax activation
How to Run This Project
1. Clone the repository
git clone https://github.com/nsrajput/iris-ann-classification.git
cd iris-ann-classification
2. Create virtual environment
python -m venv venv
3. Activate virtual environment

For Windows:

venv\Scripts\activate

For macOS/Linux:

source venv/bin/activate
4. Install dependencies
pip install -r requirements.txt
5. Train the model
python src/train_model.py
6. Make prediction
python src/predict.py
Results

The model achieves high accuracy on the Iris test dataset.

Generated result files:

results/accuracy_plot.png
results/loss_plot.png
results/confusion_matrix.png
Learning Outcomes

Through this project, I demonstrated:

How to load a dataset using Scikit-learn
How to preprocess data
How to build an ANN using TensorFlow/Keras
How to train and evaluate a classification model
How to save a trained model
How to make predictions using a saved model
How to organize a machine learning project for GitHub
Author

Prof. N. S. Rajput