import streamlit as st
import pandas as pd
import numpy as np
import cv2
from ultralytics import YOLO


st.title("Road Quality Analysis")

st.write("Upload a road image to analyze road condition using pothole detection and vibration data.")


image_file = st.file_uploader("Upload Road Image", type=["jpg", "png", "jpeg"])


model = YOLO("runs/detect/train5/weights/best.pt")

if image_file:

    
    file_bytes = np.asarray(bytearray(image_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    
    results = model(img)


    detected_img = results[0].plot()

    
    potholes = len(results[0].boxes)

    
    pothole_score = min(1, potholes / 5)

    
    data = pd.read_csv("dataset/vibration/accdata.csv")

    
    data["vibration"] = np.sqrt(
        data["accel_x"]**2 +
        data["accel_y"]**2 +
        data["accel_z"]**2
    )

    
    roughness = data["vibration"].std()

    
    vibration_score = min(1, roughness / 5)

    
    RQI = 0.6 * pothole_score + 0.4 * vibration_score

    
    if RQI < 0.3:
        condition = "🟢 Good Road"
        color = "green"
    elif RQI < 0.6:
        condition = "🟡 Moderate Road"
        color = "orange"
    else:
        condition = "🔴 Poor Road"
        color = "red"

    
    st.image(detected_img, caption="Pothole Detection Result", channels="BGR")

    
    st.subheader("Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Potholes Detected", potholes)

    with col2:
        st.metric("Vibration Score", round(vibration_score,3))

    with col3:
        st.metric("Road Quality Index", round(RQI,3))

    
    st.markdown(f"### Road Condition: :{color}[{condition}]")