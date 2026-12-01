from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split


CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

IMAGE_SIZE = 224
BATCH_SIZE = 16


# Step 1: Collect image paths and labels
def get_image_paths(folder):

    paths = []
    labels = []

    for label, class_name in enumerate(CLASS_NAMES):

        class_folder = Path(folder) / class_name

        if not class_folder.is_dir():
            raise FileNotFoundError(
                f"Folder not found: {class_folder}"
            )

        for file in sorted(class_folder.iterdir()):

            if file.suffix.lower() in [".jpg", ".jpeg", ".png"]:

                paths.append(str(file))
                labels.append(label)

    return np.array(paths), np.array(labels)


# Step 2: Preprocess MRI image
def preprocess_image(path):

    path = path.numpy().decode("utf-8")

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    # Remove noise
    image = cv2.GaussianBlur(image, (5, 5), 0)

    # Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    image = clahe.apply(image)

    # Resize image
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Normalize pixels
    image = image.astype(np.float32) / 255.0

    # Add grayscale channel
    image = np.expand_dims(image, axis=-1)

    return image


# Step 3: Convert image to TensorFlow tensor
def process_image(path, label):

    image = tf.py_function(
        func=preprocess_image,
        inp=[path],
        Tout=tf.float32
    )

    image.set_shape((224, 224, 1))

    return image, label


# Step 4: Create batch-based dataset
def create_dataset(paths, labels, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=42,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        process_image,
        num_parallel_calls=2
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(1)

    return dataset


# Step 5: Create training and validation datasets
def load_training_data():

    paths, labels = get_image_paths(
        "dataset/Training"
    )

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    train_ds = create_dataset(
        train_paths,
        train_labels,
        training=True
    )

    val_ds = create_dataset(
        val_paths,
        val_labels,
        training=False
    )

    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))

    return train_ds, val_ds


if __name__ == "__main__":

    train_ds, val_ds = load_training_data()

    print("Dataset pipeline created successfully!")