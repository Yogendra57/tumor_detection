import cv2
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
import requests
from io import BytesIO

st.set_option('deprecation.showfileUploaderEncoding', False)


def load_label_map(label_map_path):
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
    for idx, each_bbox in enumerate(bboxes):
        color = color_map.get(classes[idx], [255, 0, 0])  
        y1, x1, y2, x2 = (each_bbox * np.array([origi_shape[0], origi_shape[1], origi_shape[0], origi_shape[1]])).astype(int)

        mask = np.zeros_like(image_origi, dtype=np.uint8)
        mask[y1:y2, x1:x2] = [255, 0, 0]  
        image_origi = cv2.addWeighted(image_origi, 1, mask, 0.5, 0)

        cv2.rectangle(image_origi, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(image_origi, (x1, y2), (x2, y2 + 15), color, -1)

        cv2.putText(image_origi, f"Class: {category_index[classes[idx]]['name']}, Score: {round(scores[idx], 2)}",
                    (x1, y2 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1, cv2.LINE_AA)
    return image_origi


@st.cache(allow_output_mutation=True)
def load_custom_model(model_path):
    try:
        return tf.saved_model.load(model_path)
    except Exception as e:
        st.error(f"Error loading breast cancer model: {e}")
        return None

@st.cache(allow_output_mutation=True)
def load_classification_model_from_s3(s3_url):
    try:
        response = requests.get(s3_url)
        response.raise_for_status()
        model_bytes = BytesIO(response.content)
        return load_model(model_bytes)
    except Exception as e:
        st.error(f"Error loading classification model from S3: {e}")
        return None


st.title("Cancer Detection Web App")

cancer_type = st.sidebar.radio("Select Cancer Type", ("Breast Cancer", "Brain Cancer", "Chest Cancer"))

if cancer_type == "Breast Cancer":
    model_path = st.sidebar.text_input("Model Path", "../saved_model")  # Local path
    label_map_path = st.sidebar.text_input("Label Map Path", "../label_map.pbtxt")
    model = load_custom_model(model_path)
    category_index = load_label_map(label_map_path)
    
elif cancer_type == "Brain Cancer":
    brain_model_s3_url = "https://tumor-model-yogendra.s3.us-east-1.amazonaws.com/brain_cancer_classifier.h5"
    model = load_classification_model_from_s3(brain_model_s3_url)
    category_index = {
        0: {"id": 0, "name": "Glioma"}, 
        1: {"id": 1, "name": "Meningioma"},
        2: {"id": 2, "name": "Notumar"}, 
        3: {"id": 3, "name": "Pituitary"}
    }
    img_size = (150, 150)

elif cancer_type == "Chest Cancer":
    chest_model_s3_url = "https://tumor-model-yogendra.s3.us-east-1.amazonaws.com/chest_cancer_model.h5"
    model = load_classification_model_from_s3(chest_model_s3_url)
    category_index = {
        0: {"id": 0, "name": "Benign"}, 
        1: {"id": 1, "name": "Malignant"}, 
        2: {"id": 2, "name": "Normal"}
    }
    img_size = (224, 224)

file = st.sidebar.file_uploader("Choose an image", type=["jpg", "png"])
button = st.sidebar.button("Detect Cancer")

if button and file:
    if not model:
        st.error("Model not loaded. Check the path!")
    elif cancer_type in ["Brain Cancer", "Chest Cancer"]:
        test_image = Image.open(file).convert("RGB")
        test_image = test_image.resize(img_size)
        image_array = np.array(test_image) / 255.0  

        input_tensor = np.expand_dims(image_array, axis=0)
        prediction = model.predict(input_tensor)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)

        st.image(test_image, caption=f"Predicted: {category_index[predicted_class]['name']} (Confidence: {confidence:.2f})", width=400)

    elif cancer_type == "Breast Cancer":
        test_image = Image.open(file).convert("RGB")
        origi_shape = np.asarray(test_image).shape
        image_resized = np.array(test_image.resize((150, 150)))

        input_tensor = tf.convert_to_tensor(image_resized)
        input_tensor = input_tensor[tf.newaxis, ...]
        detections_output = model(input_tensor)
        num_detections = int(detections_output.pop("num_detections"))
        detections = {key: value[0, :num_detections].numpy() for key, value in detections_output.items()}
        detections["num_detections"] = num_detections

        indexes = np.where(detections["detection_scores"] > 0.6)
        bboxes = detections["detection_boxes"][indexes]
        classes = detections["detection_classes"][indexes].astype(np.int64)
        scores = detections["detection_scores"][indexes]

        if len(bboxes) == 0:
            st.error("No cancer detected!")
        else:
            st.success("Cancer detected!")

            best_index = np.argmax(scores)
            detected_class = category_index[classes[best_index]]['name']
            confidence_score = scores[best_index]

            image_origi = np.array(test_image.resize((origi_shape[1], origi_shape[0])))
            image_origi = plot_boxes_and_mask_on_img(
                {1: [255, 0, 0]}, classes, bboxes, scores, category_index, image_origi, origi_shape)

            st.image(Image.fromarray(image_origi), caption=f"Detected Class: {detected_class} ,Confidence Score: {confidence_score:.2f}", width=400)
