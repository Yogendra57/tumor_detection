import os
import numpy as np
import cv2
from PIL import Image
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load your trained model
model = load_model("saved_model.h5")

# Class labels (in the same order as used in training)
class_labels = ['benign', 'malignant', 'normal']

# Image preprocessing
def preprocess_image(image):
    image = image.resize((224, 224))
    image_array = img_to_array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array

# Get mask image path from the base filename
def get_mask_path(filename, root_dir="/Users/yug/breast_cancer_web_app/dataset"):
    if "_mask" in filename:
        return None
    base = filename.split('.')[0]
    mask_filename = base + "_mask.png"
    for root, dirs, files in os.walk(root_dir):
        if mask_filename in files:
            return os.path.join(root, mask_filename)
    return None

# Get bounding box from mask image
def get_bounding_box_from_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        x, y, w, h = cv2.boundingRect(contours[0])
        return x, y, x + w, y + h
    return None

# Streamlit UI
st.title("🩺 Breast Cancer Detection from Ultrasound Image")

uploaded_file = st.file_uploader("Upload an Ultrasound Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    filename = uploaded_file.name
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Detect Cancer"):
        preprocessed = preprocess_image(image)
        prediction = model.predict(preprocessed)[0]
        predicted_class = class_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        # Try finding and drawing the bounding box from mask
        mask_path = get_mask_path(filename)
        np_image = np.array(image)

        if mask_path:
            box = get_bounding_box_from_mask(mask_path)
            if box:
                x1, y1, x2, y2 = box
                overlay = np_image.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)
                alpha = 0.5
                np_image = cv2.addWeighted(overlay, alpha, np_image, 1 - alpha, 0)

        st.image(np_image, caption=f"Prediction: {predicted_class} ({confidence:.2f}%)", use_column_width=True)
