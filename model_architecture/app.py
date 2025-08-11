import cv2
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
st.set_option('deprecation.showfileUploaderEncoding', False)

def load_label_map(label_map_path):
    """
    Reads label map in the format of .pbtxt and parse into dictionary
    """
    label_map = {}
    try:
        with open(label_map_path, "r") as label_file:
            for line in label_file:
                if "id" in line:
                    label_index = int(line.split(":")[-1])
                    label_name = next(label_file).split(":")[-1].strip().strip('"')
                    label_map[label_index] = {"id": label_index, "name": label_name}
    except Exception as e:
        st.error(f"Error loading label map: {e}")
    return label_map

def plot_boxes_and_mask_on_img(color_map, classes, bboxes, scores, category_index, image_origi, origi_shape):
    """Draws bounding boxes and masks the specific detected cancerous regions on the image."""
    for idx, each_bbox in enumerate(bboxes):
        color = color_map.get(classes[idx], [0, 255, 255])  # Default to yellow if not found

        # Get bounding box coordinates
        y1, x1, y2, x2 = (each_bbox * np.array([origi_shape[0], origi_shape[1], origi_shape[0], origi_shape[1]])).astype(int)

        # Create mask overlay
        mask = np.zeros_like(image_origi, dtype=np.uint8)
        mask[y1:y2, x1:x2] = [255, 0, 0]  # Red mask
        image_origi = cv2.addWeighted(image_origi, 1, mask, 0.5, 0)

        # Draw bounding box
        cv2.rectangle(image_origi, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        cv2.rectangle(image_origi, (x1, y2), (x2, y2 + 15), color, -1)

        # Insert label class & score
        cv2.putText(image_origi, f"Class: {category_index[classes[idx]]['name']}, Score: {round(scores[idx], 2)}",
                    (x1, y2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1, cv2.LINE_AA)
    return image_origi

@st.cache(allow_output_mutation=True)
def load_custom_model(model_path):
    """Loads the TensorFlow model."""
    try:
        return tf.saved_model.load(model_path)
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Streamlit App Title
st.title("Breast Cancer Detection Web App")

# Sidebar Inputs
model_path = st.sidebar.text_input("Model Path", "../saved_model")
label_map_path = st.sidebar.text_input("Label Map Path", "../label_map.pbtxt")
file = st.sidebar.file_uploader("Choose an image", type=["jpg", "png"])
button = st.sidebar.button("Detect Breast Cancer")

# Load Model & Label Map
model = load_custom_model(model_path)
category_index = load_label_map(label_map_path)

# Color map for labels
color_map = {
    1: [255, 0, 0],  # bad -> red
    2: [0, 255, 0]   # good -> green
}

if button and file:
    if not model:
        st.error("Model not loaded. Check the path!")
    elif not category_index:
        st.error("Label map not loaded. Check the path!")
    else:
        st.text("Running inference...")

        # Open and preprocess the image
        test_image = Image.open(file).convert("RGB")
        origi_shape = np.asarray(test_image).shape
        image_resized = np.array(test_image.resize((640, 640)))

        # Convert image to Tensor
        input_tensor = tf.convert_to_tensor(image_resized)
        input_tensor = input_tensor[tf.newaxis, ...]

        # Run inference
        detections_output = model(input_tensor)
        num_detections = int(detections_output.pop("num_detections"))
        detections = {key: value[0, :num_detections].numpy() for key, value in detections_output.items()}
        detections["num_detections"] = num_detections

        # Filter out predictions below threshold
        indexes = np.where(detections["detection_scores"] > 0.7)
        bboxes = detections["detection_boxes"][indexes]
        classes = detections["detection_classes"][indexes].astype(np.int64)
        scores = detections["detection_scores"][indexes]

        # If no boxes detected
        if len(bboxes) == 0:
            st.error("No boxes predicted!")
        else:
            st.success("Predictions found!")

            # Plot bounding boxes and masks
            image_origi = np.array(test_image.resize((origi_shape[1], origi_shape[0])))
            image_origi = plot_boxes_and_mask_on_img(color_map, classes, bboxes, scores, category_index, image_origi, origi_shape)

            # Show Image with Predictions
            st.image(Image.fromarray(image_origi), caption="Image with Predictions", width=400)
            st.markdown("### Predicted Boxes:")
            for idx in range(len(bboxes)):
                st.markdown(f"* Class: {category_index[classes[idx]]['name']}, Confidence Score: {round(scores[idx], 2)}")
