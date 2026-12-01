import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from dataset_loader import load_dataset, CLASS_NAMES


# Step 1: Load saved CNN model
print("Loading trained CNN model...")

model = tf.keras.models.load_model(
    "models/brain_tumor_improved.keras"
)

print("Model loaded successfully!")


# Step 2: Load testing dataset
print("\nLoading testing dataset...")

X_test, y_test = load_dataset("dataset/Testing")

print("Testing images:", X_test.shape)
print("Testing labels:", y_test.shape)


# Step 3: Evaluate model
test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    batch_size=16
)

print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))


# Step 4: Predict classes
predictions = model.predict(
    X_test,
    batch_size=16
)

y_pred = np.argmax(predictions, axis=1)


# Step 5: Classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# Step 6: Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(len(CLASS_NAMES)))
)

print("\nConfusion Matrix:")
print(cm)


# Step 7: Visualize confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

disp.plot(cmap="Blues", values_format="d")

plt.title("Brain Tumor CNN - Confusion Matrix")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig("models/confusion_matrix.png")
plt.show()