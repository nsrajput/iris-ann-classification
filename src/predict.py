"""
Prediction Script for Iris Flower Classification

This script loads the trained ANN model and predicts
the Iris flower class for a new input sample.
"""

import numpy as np
from tensorflow.keras.models import load_model
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Step 1: Load Iris dataset for scaler recreation
# --------------------------------------------------

iris = load_iris()

X = iris.data
y = iris.target
target_names = iris.target_names


# --------------------------------------------------
# Step 2: Train-test split same as training script
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# Step 3: Recreate scaler
# --------------------------------------------------

scaler = StandardScaler()
scaler.fit(X_train)


# --------------------------------------------------
# Step 4: Load trained model
# --------------------------------------------------

model = load_model("models/iris_ann_model.keras")


# --------------------------------------------------
# Step 5: New flower sample
# Format:
# [sepal length, sepal width, petal length, petal width]
# --------------------------------------------------

new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])


# --------------------------------------------------
# Step 6: Scale sample and predict
# --------------------------------------------------

new_sample_scaled = scaler.transform(new_sample)

prediction_probabilities = model.predict(new_sample_scaled)
predicted_class_index = np.argmax(prediction_probabilities)
predicted_flower = target_names[predicted_class_index]


# --------------------------------------------------
# Step 7: Display result
# --------------------------------------------------

print("Input sample:", new_sample[0])
print("Prediction probabilities:", prediction_probabilities[0])
print("Predicted class index:", predicted_class_index)
print("Predicted flower:", predicted_flower)