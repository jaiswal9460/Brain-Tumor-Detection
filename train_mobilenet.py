from pathlib import Path

import tensorflow as tf
import matplotlib.pyplot as plt

from dataset_pipeline import load_training_data
from mobilenet_model import create_mobilenet_model


def main():

    # Reproducibility
    tf.keras.utils.set_random_seed(42)

    # Create models folder
    Path("models").mkdir(exist_ok=True)

    # Load existing training and validation datasets
    train_ds, val_ds = load_training_data()

    # Create MobileNetV2 model
    model = create_mobilenet_model()

    model.summary()

    # Training callbacks
    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            "models/brain_tumor_mobilenet.keras",
            monitor="val_loss",
            save_best_only=True
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.000001
        )
    ]

    # Train classification head
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=callbacks
    )

    # Save training graphs
    for metric in ["accuracy", "loss"]:

        plt.figure(figsize=(8, 5))

        plt.plot(
            history.history[metric],
            label="Training"
        )

        plt.plot(
            history.history[f"val_{metric}"],
            label="Validation"
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric.title())
        plt.title(f"MobileNetV2 {metric.title()}")

        plt.legend()
        plt.grid(True)

        plt.savefig(
            f"models/mobilenet_{metric}.png"
        )

        plt.close()

    print("\nMobileNetV2 training completed!")
    print("Saved model: models/brain_tumor_mobilenet.keras")


if __name__ == "__main__":
    main()