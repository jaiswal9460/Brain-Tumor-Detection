from pathlib import Path

import tensorflow as tf
import matplotlib.pyplot as plt

from dataset_pipeline import load_training_data
from improved_model import create_improved_model


def main():

    tf.keras.utils.set_random_seed(42)

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    # Load datasets
    train_ds, val_ds = load_training_data()

    # Create improved CNN
    model = create_improved_model()

    model.summary()

    # Callbacks
    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            "models/brain_tumor_improved.keras",
            monitor="val_loss",
            save_best_only=True
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=0.00001
        )
    ]

    # Train
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=35,
        callbacks=callbacks
    )

    # Save accuracy graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["accuracy"],
        label="Training"
    )

    plt.plot(
        history.history["val_accuracy"],
        label="Validation"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Improved CNN Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig("models/improved_accuracy.png")
    plt.close()

    # Save loss graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Improved CNN Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig("models/improved_loss.png")
    plt.close()

    print("Improved CNN training completed!")


if __name__ == "__main__":
    main()