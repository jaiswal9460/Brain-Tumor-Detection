import os

dataset_path = "dataset/Training"

categories = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

total_images = 0

for category in categories:

    folder_path = os.path.join(dataset_path, category)

    images = os.listdir(folder_path)

    image_count = len([
        image for image in images
        if image.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    print(category, ":", image_count)

    total_images += image_count

print("-----------------------")
print("Total images:", total_images)