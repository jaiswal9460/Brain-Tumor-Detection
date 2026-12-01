import tensorflow as tf
from tensorflow.keras import layers, Model


def create_mobilenet_model():

    # Input: grayscale MRI image
    inputs = layers.Input(shape=(224, 224, 1))

    # Convert grayscale image to 3 channels
    x = layers.Concatenate()([inputs, inputs, inputs])

    # Convert pixel range [0, 1] to [-1, 1]
    x = layers.Rescaling(scale=2.0, offset=-1.0)(x)

    # Load MobileNetV2 pretrained on ImageNet
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers
    base_model.trainable = False

    # Extract features
    x = base_model(x, training=False)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation="relu")(x)

    x = layers.Dropout(0.4)(x)

    # Four output classes
    outputs = layers.Dense(4, activation="softmax")(x)

    model = Model(inputs=inputs, outputs=outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = create_mobilenet_model()
    model.summary()