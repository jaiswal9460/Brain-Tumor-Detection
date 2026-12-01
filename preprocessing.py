import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


IMAGE_SIZE = 224


# -----------------------------------------
# Function 1: Preprocess MRI Image
# -----------------------------------------

def preprocess_image(image_path):

    # Step 1: Read MRI image in grayscale
    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    # Step 2: Apply Gaussian Blur
    # Used for noise reduction
    blurred = cv2.GaussianBlur(
        image,
        (5, 5),
        0
    )

    # Step 3: Apply CLAHE
    # Used for contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(blurred)

    # Step 4: Resize image to 224 x 224
    resized = cv2.resize(
        enhanced,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Step 5: Normalize pixel values
    # Convert range [0, 255] to [0, 1]
    normalized = resized.astype(np.float32) / 255.0

    return image, blurred, enhanced, resized, normalized


# -----------------------------------------
# Function 2: Prepare Image for CNN
# -----------------------------------------

def prepare_for_cnn(image_path):

    # Apply preprocessing
    original, blurred, enhanced, resized, normalized = (
        preprocess_image(image_path)
    )

    # Add grayscale channel dimension
    # (224, 224) -> (224, 224, 1)
    normalized = np.expand_dims(
        normalized,
        axis=-1
    )

    return normalized


# -----------------------------------------
# Function 3: Prepare Single Image for Prediction
# -----------------------------------------

def prepare_for_prediction(image_path):

    # Preprocess image
    image = prepare_for_cnn(image_path)

    # Add batch dimension
    # (224, 224, 1) -> (1, 224, 224, 1)
    image = np.expand_dims(
        image,
        axis=0
    )

    return image


# -----------------------------------------
# Function 4: Visualize Preprocessing
# -----------------------------------------

def demo_preprocessing():

    folder = Path("dataset/Training/glioma")

    # Find all image files
    image_files = sorted(
        file for file in folder.iterdir()
        if file.suffix.lower() in [
            ".jpg",
            ".jpeg",
            ".png"
        ]
    )

    if not image_files:
        raise FileNotFoundError(
            "No MRI images found in dataset/Training/glioma"
        )

    # Select first MRI image
    image_path = image_files[0]

    print("Processing:", image_path)

    # Apply preprocessing
    original, blurred, enhanced, resized, normalized = (
        preprocess_image(image_path)
    )

    images = [
        original,
        blurred,
        enhanced,
        resized,
        normalized
    ]

    titles = [
        "Original MRI",
        "Gaussian Blur",
        "CLAHE Enhancement",
        "Resized 224x224",
        "Normalized Image"
    ]

    # Create visualization
    plt.figure(figsize=(15, 5))

    for i in range(len(images)):

        plt.subplot(1, 5, i + 1)

        plt.imshow(
            images[i],
            cmap="gray",
            vmin=0,
            vmax=1 if i == 4 else 255
        )

        plt.title(titles[i])

        plt.axis("off")

    plt.tight_layout()

    plt.show()

    # Print image information
    print("\nImage Information")
    print("----------------------------")

    print("Original shape:", original.shape)

    print("Blurred shape:", blurred.shape)

    print("Enhanced shape:", enhanced.shape)

    print("Resized shape:", resized.shape)

    print("Normalized shape:", normalized.shape)

    print("Minimum pixel value:", normalized.min())

    print("Maximum pixel value:", normalized.max())

    # CNN input shape
    cnn_image = prepare_for_cnn(image_path)

    print("CNN input shape:", cnn_image.shape)

    # Prediction input shape
    prediction_image = prepare_for_prediction(image_path)

    print("Prediction input shape:", prediction_image.shape)


# -----------------------------------------
# Main Function
# -----------------------------------------

if __name__ == "__main__":

    demo_preprocessing()