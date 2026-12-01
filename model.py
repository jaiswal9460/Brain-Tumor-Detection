import tensorflow as tf

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    GlobalAveragePooling2D,
    Dense,
    Dropout
)


def create_model():

    model = Sequential([

        # Input image: 224 x 224 grayscale
        Input(shape=(224, 224, 1)),

        # First convolution block
        Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        MaxPooling2D((2, 2)),

        # Second convolution block
        Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        MaxPooling2D((2, 2)),

        # Third convolution block
        Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        MaxPooling2D((2, 2)),

        # Fourth convolution block
        Conv2D(
            256,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        MaxPooling2D((2, 2)),

        # Convert feature maps into a vector
        GlobalAveragePooling2D(),

        # Fully connected layer
        Dense(
            128,
            activation="relu"
        ),

        # Reduce overfitting
        Dropout(0.5),

        # Four output categories
        Dense(
            4,
            activation="softmax"
        )

    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":

    model = create_model()

    model.summary()