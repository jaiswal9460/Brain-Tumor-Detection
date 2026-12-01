from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split

from dataset_loader import load_dataset
from model import create_model


def main():

    # Set random seed for reproducibility
    tf.keras.utils.set_random_seed(42)

    # Create models directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    # Step 1: Load MRI dataset
    print("Loading MRI dataset...", flush=True)

    X, y = load_dataset("dataset/Training")

    print("Images shape:", X.shape)
    print("Labels shape:", y.shape)

    # Step 2: Split dataset into training and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training images:", len(y_train))
    print("Validation images:", len(y_val))

    # Step 3: Create CNN model
    model = create_model()

    model.summary()

    # Step 4: Define callbacks
    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            str(models_dir / "brain_tumor_model.keras"),
            monitor="val_loss",
            save_best_only=True
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )

    ]

    # Step 5: Train CNN
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=16,
        callbacks=callbacks
    )

    # Step 6: Plot accuracy and loss
    for metric in ("accuracy", "loss"):

        plt.figure(figsize=(8, 5))

        plt.plot(
            history.history[metric],
            label=f"Training {metric}"
        )

        plt.plot(
            history.history[f"val_{metric}"],
            label=f"Validation {metric}"
        )

        plt.xlabel("Epoch")
        plt.ylabel(metric.title())
        plt.title(f"Training and Validation {metric.title()}")

        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(models_dir / f"{metric}.png")
        plt.close()

    print("\nTraining completed successfully!")
    print("Best model saved at: models/brain_tumor_model.keras")


if __name__ == "__main__":
    main()