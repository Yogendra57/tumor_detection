import cv2
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model

st.set_option('deprecation.showfileUploaderEncoding', False)

def plot_brain_cancer_regions(image, mask_threshold=100):
    """
    Highlights brain cancer regions by detecting abnormal intensity regions.
    It applies OpenCV's contour detection to find tumors and draw bounding boxes.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)  # Convert image to grayscale
    _, binary_mask = cv2.threshold(gray, mask_threshold, 255, cv2.THRESH_BINARY)  # Apply threshold

    # Find contours (possible tumor regions)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)  # Draw blue bounding box
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), -1)  # Fill box with red (transparent)
    
    return image

@st.cache(allow_output_mutation=True)
def load_brain_cancer_model(model_path):
    """Loads the Brain Cancer Model."""
    try:
        return load_model(model_path)
    except Exception as e:
        st.error(f"Error loading brain cancer model: {e}")
        return None

# Streamlit App Title
st.title("Cancer Detection Web App")

# Sidebar Inputs
cancer_type = st.sidebar.radio("Select Cancer Type", ("Breast Cancer", "Brain Cancer"))

if cancer_type == "Brain Cancer":
    model_path = st.sidebar.text_input("Brain Cancer Model Path", "brain_cancer_classifier.h5")
    model = load_brain_cancer_model(model_path)
    category_index = {0: {"id": 0, "name": "Glioma"}, 1: {"id": 1, "name": "Meningioma"},
                      2: {"id": 2, "name": "Notumar"}, 3: {"id": 3, "name": "Pituitary"}}

# File Upload
file = st.sidebar.file_uploader("Choose an image", type=["jpg", "png"])
button = st.sidebar.button("Detect Cancer")

if button and file:
    if not model:
        st.error("Model not loaded. Check the path!")
    else:
        st.text("Running inference...")

        test_image = Image.open(file).convert("RGB")
        image_resized = np.array(test_image.resize((150, 150)))
        
        if cancer_type == "Brain Cancer":
            input_tensor = np.expand_dims(image_resized, axis=0) / 255.0  # Normalize
            prediction = model.predict(input_tensor)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction)
            
            # Convert to OpenCV format
            image_cv = np.array(test_image)
            highlighted_image = plot_brain_cancer_regions(image_cv)

            st.image(highlighted_image, caption=f"Predicted: {category_index[predicted_class]['name']} (Confidence: {confidence:.2f})", width=400)
