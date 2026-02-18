import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

# Page settings
st.set_page_config(page_title="Vehicle Number Plate Detection", layout="centered")

st.title("🚗 Vehicle Number Plate Detection using YOLOv8")
st.write("Upload an image to detect vehicle number plate")

# Load model
@st.cache_resource
def load_model():
    model = YOLO("number_plate_detection_model.pt")   # change name if different
    return model

model = load_model()

# Upload image
uploaded_file = st.file_uploader("Upload vehicle image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Number Plate"):
        with st.spinner("Detecting number plate..."):

            img_array = np.array(image)

            results = model.predict(img_array, conf=0.4)

            annotated = results[0].plot()
            annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

            st.image(annotated, caption="Detection Result", use_container_width=True)
            st.success("Detection completed successfully")
