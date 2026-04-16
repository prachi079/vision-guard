import cv2
import numpy as np
import os
import streamlit as st
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(_file_))
MODEL_PATH = os.path.join(BASE_DIR, 'my_model.h5')

# Face detection classifier
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

@st.cache_resource
def load_my_model():
    if os.path.exists(MODEL_PATH):
        try:
            return load_model(MODEL_PATH)
        except:
            return None
    return None

def predict_logic(uploaded_file):
    model = load_my_model()
    if model is None:
        return "MODEL_MISSING"

    # Image reading
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    
    if img is None:
        return "Error: Image format not supported."

    # --- STEP 1: FACE DETECTION ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5) # Accuracy badha di
    
    if len(faces) == 0:
        return "FACE_NOT_FOUND" 

    # --- STEP 2: PREDICTION ---
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (128, 128))
    img_final = img_resized.astype('float32') / 255.0
    img_final = np.expand_dims(img_final, axis=0)

    prediction = model.predict(img_final)[0][0]
    
    # Simple Logic: Agar dummy model hai toh thoda variation dikhane ke liye
    # Actual project mein yahan professional weights use hote hain
    return float(prediction)