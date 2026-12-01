import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from dataset_pipeline import load_training_data, CLASS_NAMES


def evaluate_model(model_path, val_ds):

    print(f"\nEvaluating: {model_path}")

    model = tf.keras.models.load_model(model_path)

    predictions = model.predict(val_ds, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    y_true = np.concatenate([
        labels.numpy()
        for _, labels in val_ds
    ])

    print(
        "Accuracy:",
        round(accuracy_score(y_true, y_pred) * 100, 2),
        "%"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            digits=4
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


def main():

    _, val_ds = load_training_data()

    evaluate_model(
        "models/brain_tumor_model.keras",
        val_ds
    )

    evaluate_model(
        "models/brain_tumor_mobilenet.keras",
        val_ds
    )


if __name__ == "__main__":
    main()