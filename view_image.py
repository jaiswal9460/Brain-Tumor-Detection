import cv2
import matplotlib.pyplot as plt

image_path = "dataset/Training/glioma/Tr-gl_5.jpg"

image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if image is None:
    raise FileNotFoundError(
        "Image not found. Check the filename in your dataset."
    )

print("Image shape:", image.shape)

plt.imshow(image, cmap="gray")

plt.title("Original Brain MRI")

plt.axis("off")

plt.show()