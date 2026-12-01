import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from dataset_loader import load_dataset, CLASS_NAMES


# Load original CNN
model = tf.keras.models.load_model(
    "models/brain_tumor_model.keras"
)

# Load test dataset
X_test, y_test = load_dataset("dataset/Testing")

# Predict
predictions = model.predict(X_test, batch_size=16)

y_pred = np.argmax(predictions, axis=1)


# Find tumor images predicted as no tumor
no_tumor_label = CLASS_NAMES.index("notumor")

wrong_indices = np.where(
    (y_test != no_tumor_label) &
    (y_pred == no_tumor_label)
)[0]

print(
    "Tumor images incorrectly predicted as no tumor:",
    len(wrong_indices)
)


# Display up to 12 incorrect predictions
num_images = min(12, len(wrong_indices))

fig, axes = plt.subplots(3, 4, figsize=(12, 9))

for ax in axes.flat:
    ax.axis("off")

if num_images > 0:
    for i, index in enumerate(wrong_indices[:num_images]):
        axes.flat[i].imshow(
            X_test[index].squeeze(),
            cmap="gray"
        )

        actual = CLASS_NAMES[y_test[index]]
        predicted = CLASS_NAMES[y_pred[index]]
        confidence = predictions[index][y_pred[index]] * 100

        axes.flat[i].set_title(
            f"Actual: {actual}\n"
            f"Predicted: {predicted}\n"
            f"Confidence: {confidence:.1f}%"
        )
else:
    axes.flat[0].text(
        0.5,
        0.5,
        "No tumor images\nwere misclassified\nas 'notumor'",
        ha="center",
        va="center",
        fontsize=12,
        color="black",
    )

plt.tight_layout()
plt.savefig("models/misclassified_images.png")
plt.show()