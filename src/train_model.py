"""
ANN Model for Iris Flower Classification

This script:
1. Loads the Iris dataset
2. Saves the dataset as CSV
3. Preprocesses the data
4. Builds an Artificial Neural Network using Keras
5. Trains the model
6. Evaluates the model
7. Saves the trained model
8. Saves accuracy, loss, and confusion matrix plots
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical


# --------------------------------------------------
# Step 1: Create required folders if not available
# --------------------------------------------------

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# --------------------------------------------------
# Step 2: Load Iris Dataset
# --------------------------------------------------

iris = load_iris()

X = iris.data
y = iris.target

feature_names = iris.feature_names
target_names = iris.target_names

print("Feature names:", feature_names)
print("Target names:", target_names)
print("Dataset shape:", X.shape)


# --------------------------------------------------
# Step 3: Save dataset as CSV for GitHub visibility
# --------------------------------------------------

df = pd.DataFrame(X, columns=feature_names)
df["target"] = y
df["flower_name"] = df["target"].apply(lambda x: target_names[x])

df.to_csv("data/iris_dataset.csv", index=False)

print("Dataset saved to data/iris_dataset.csv")


# --------------------------------------------------
# Step 4: Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


# --------------------------------------------------
# Step 5: Feature scaling
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# --------------------------------------------------
# Step 6: One-hot encoding of output labels
# --------------------------------------------------

y_train_encoded = to_categorical(y_train, num_classes=3)
y_test_encoded = to_categorical(y_test, num_classes=3)


# --------------------------------------------------
# Step 7: Build ANN Model
# --------------------------------------------------

model = Sequential()

model.add(Dense(16, activation="relu", input_shape=(4,)))
model.add(Dense(12, activation="relu"))
model.add(Dense(3, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# --------------------------------------------------
# Step 8: Train the model
# --------------------------------------------------

history = model.fit(
    X_train_scaled,
    y_train_encoded,
    validation_data=(X_test_scaled, y_test_encoded),
    epochs=100,
    batch_size=8,
    verbose=1
)


# --------------------------------------------------
# Step 9: Evaluate the model
# --------------------------------------------------

test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test_encoded)

print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# --------------------------------------------------
# Step 10: Predictions
# --------------------------------------------------

y_pred_prob = model.predict(X_test_scaled)
y_pred = np.argmax(y_pred_prob, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

print("Accuracy Score:", accuracy_score(y_test, y_pred))


# --------------------------------------------------
# Step 11: Confusion Matrix
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=target_names,
    yticklabels=target_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Iris ANN Classification")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png")
plt.close()

print("Confusion matrix saved to results/confusion_matrix.png")


# --------------------------------------------------
# Step 12: Accuracy Plot
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/accuracy_plot.png")
plt.close()

print("Accuracy plot saved to results/accuracy_plot.png")


# --------------------------------------------------
# Step 13: Loss Plot
# --------------------------------------------------

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Model Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/loss_plot.png")
plt.close()

print("Loss plot saved to results/loss_plot.png")


# --------------------------------------------------
# Step 14: Save the trained model
# --------------------------------------------------

model.save("models/iris_ann_model.keras")

print("Model saved to models/iris_ann_model.keras")
print("\nTraining completed successfully.")