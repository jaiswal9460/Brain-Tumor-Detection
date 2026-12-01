import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path


IMAGE_SIZE = 224
BATCH_SIZE = 16

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


def preprocess_image(path):

    # Read image in grayscale
    image = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    # Gaussian noise reduction
    image = cv2.GaussianBlur(
        image,
        (5, 5),
        0
    )

    # CLAHE enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    image = clahe.apply(image)

    # Resize
    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Normalize
    image = image.astype(np.float32) / 255.0

    # Add channel dimension
    image = np.expand_dims(image, axis=-1)

    return image


def load_dataset(folder):

    images = []
    labels = []

    for label, category in enumerate(CLASS_NAMES):

        category_path = Path(folder) / category

        files = sorted(
            file
            for file in category_path.iterdir()
            if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
        )

        for file in files:

            image = preprocess_image(str(file))

            images.append(image)
            labels.append(label)

        print(f"Loaded {len(files)} images from {category}")

    X = np.array(images, dtype=np.float32)

    y = np.array(labels, dtype=np.int32)

    return X, y


if __name__ == "__main__":

    X, y = load_dataset("dataset/Training")

    print("Images shape:", X.shape)
    print("Labels shape:", y.shape)