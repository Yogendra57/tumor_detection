import streamlit as st
import tensorflow as tf
import numpy as np
import requests
from io import BytesIO

# Function to load a model from S3 URL
def load_model_from_s3(url):
    response = requests.get(url)
    response.raise_for_status()
    return tf.keras.models.load_model(BytesIO(response.content), compile=False)

# Load models
brain_model = load_model_from_s3("https://tumor-model-yogendra.s3.us-east-1.amazonaws.com/brain_cancer_classifier.h5")
chest_model = load_model_from_s3("https://tumor-model-yogendra.s3.us-east-1.amazonaws.com/chest_cancer_model.h5")

# Your existing preprocess function
def preprocess_image(img, target_size):
    img = img.resize(target_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

# Streamlit UI
st.title("Cancer Prediction App")

option = st.selectbox("Select Cancer Type", ("Brain Cancer", "Chest Cancer"))

uploaded_file = st.file_uploader("Upload MRI/X-Ray Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    from PIL import Image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Predict"):
        if option == "Brain Cancer":
            img_array = preprocess_image(image, target_size=(224, 224))
            prediction = brain_model.predict(img_array)
            result = np.argmax(prediction)
            st.write(f"Prediction: {result}")

        elif option == "Chest Cancer":
            img_array = preprocess_image(image, target_size=(224, 224))
            prediction = chest_model.predict(img_array)
            result = np.argmax(prediction)
            st.write(f"Prediction: {result}")
