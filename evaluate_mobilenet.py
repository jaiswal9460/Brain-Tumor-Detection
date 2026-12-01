import numpy as np
import tensorflow as tf

from sklearn.metrics import classification_report, confusion_matrix

from dataset_pipeline import load_training_data, CLASS_NAMES


def main():

    # Load best saved MobileNetV2
    model = tf.keras.models.load_model(
        "models/brain_tumor_mobilenet.keras"
    )

    print("MobileNetV2 loaded successfully!")

    # Load validation dataset
    _, val_ds = load_training_data()

    # Evaluate
    loss, accuracy = model.evaluate(val_ds)

    print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")
    print(f"Validation Loss: {loss:.4f}")

    # Predict validation images
    predictions = model.predict(val_ds)

    y_pred = np.argmax(predictions, axis=1)

    # Extract actual labels in dataset order
    y_true = np.concatenate([
        labels.numpy()
        for _, labels in val_ds
    ])

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            digits=4
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(y_true, y_pred)
    )


if __name__ == "__main__":
    main()