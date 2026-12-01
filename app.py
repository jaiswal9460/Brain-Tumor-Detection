import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from pathlib import Path


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)


# --------------------------------------------------
# Class Names
# --------------------------------------------------

CLASS_NAMES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


# --------------------------------------------------
# Model Paths
# --------------------------------------------------

MODEL_PATHS = {
    "Original CNN": "models/brain_tumor_model.keras",
    "MobileNetV2": "models/brain_tumor_mobilenet.keras"
}


# --------------------------------------------------
# Load Trained Model
# --------------------------------------------------

@st.cache_resource
def load_cnn_model(model_path):

    model = tf.keras.models.load_model(model_path)

    return model


# --------------------------------------------------
# Image Preprocessing
# --------------------------------------------------

def preprocess_image(image):

    # Convert uploaded image to grayscale
    image = np.array(image.convert("L"))

    # Apply Gaussian Blur
    image = cv2.GaussianBlur(
        image,
        (5, 5),
        0
    )

    # Apply CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    image = clahe.apply(image)

    # Resize to 224 x 224
    image = cv2.resize(
        image,
        (224, 224)
    )

    # Normalize pixel values between 0 and 1
    image = image.astype(np.float32) / 255.0

    # Add channel dimension
    image = np.expand_dims(image, axis=-1)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    return image


# --------------------------------------------------
# Streamlit User Interface
# --------------------------------------------------

st.title("🧠 Brain Tumor Detection Using Deep Learning")

st.write(
    "This application classifies brain MRI images "
    "using CNN and MobileNetV2 architectures."
)

st.warning(
    "⚠️ This application is for educational and research "
    "purposes only. It is not intended for medical diagnosis."
)


# --------------------------------------------------
# Model Selection
# --------------------------------------------------

st.subheader("1. Select Deep Learning Model")

model_choice = st.selectbox(
    "Choose a model:",
    ["Original CNN", "MobileNetV2"]
)

model_path = MODEL_PATHS[model_choice]

st.info(f"Selected Model: {model_choice}")


# --------------------------------------------------
# Upload MRI Image
# --------------------------------------------------

st.subheader("2. Upload Brain MRI Image")

uploaded_file = st.file_uploader(
    "Choose an MRI image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Brain MRI",
            width=300
        )

        if st.button("Predict Brain Tumor"):

            if not Path(model_path).exists():

                st.error(
                    f"Model file not found: {model_path}"
                )

            else:

                with st.spinner("Analyzing MRI image..."):

                    # Load selected model
                    model = load_cnn_model(model_path)

                    # Preprocess MRI image
                    processed_image = preprocess_image(image)

                    # Make prediction
                    predictions = model.predict(
                        processed_image,
                        verbose=0
                    )

                    # Extract probabilities
                    probabilities = predictions[0]

                    # Find predicted class
                    predicted_index = int(
                        np.argmax(probabilities)
                    )

                    predicted_class = CLASS_NAMES[
                        predicted_index
                    ]

                    # Model confidence
                    confidence = float(
                        probabilities[predicted_index] * 100
                    )

                # ----------------------------------
                # Display Prediction Result
                # ----------------------------------

                st.subheader("3. Prediction Result")

                st.success(
                    f"Predicted Class: {predicted_class.upper()}"
                )

                st.write(
                    f"**Model:** {model_choice}"
                )

                st.write(
                    f"**Model Score:** {confidence:.2f}%"
                )

                # ----------------------------------
                # Display Class Probabilities
                # ----------------------------------

                st.subheader("4. Class Probabilities")

                for i, class_name in enumerate(CLASS_NAMES):

                    probability = float(probabilities[i])

                    st.write(
                        f"**{class_name.capitalize()}: "
                        f"{probability * 100:.2f}%**"
                    )

                    st.progress(probability)

                st.caption(
                    "The displayed scores are model outputs, "
                    "not clinically validated probabilities."
                )

    except Exception as error:

        st.error(
            f"An error occurred: {error}"
        )


# --------------------------------------------------
# Model Information
# --------------------------------------------------

st.divider()

st.subheader("About the Models")

st.write(
    """
    **Original CNN**
    - Custom convolutional neural network
    - Four convolutional blocks
    - Max pooling
    - Global average pooling
    - Dense layers
    - Softmax classification

    **MobileNetV2**
    - Transfer learning
    - ImageNet pretrained weights
    - Lightweight convolutional architecture
    - Global average pooling
    - Dense classification head
    - Softmax classification
    """
)

st.divider()

st.caption(
    "Brain Tumor Detection | TensorFlow | OpenCV | Streamlit"
)