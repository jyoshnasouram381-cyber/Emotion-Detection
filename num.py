import streamlit as st
import cv2
import numpy as np
from PIL import Image
import random

# --------------------------
# Page Config
# --------------------------
st.set_page_config(page_title="AI Emotion Detector", layout="wide")
st.title("😊 AI Emotion Detection App (Simulation Mode)")

# --------------------------
# Sidebar Instructions
# --------------------------
st.sidebar.header("ℹ️ Instructions")
st.sidebar.markdown("""
1. Upload an image with a clear face
2. The app will detect faces and simulate emotion prediction
3. Get smart responses based on detected emotions

**Note:** Using simulation mode (TensorFlow not supported on Python 3.13+)
""")

# --------------------------
# Emotion labels
# --------------------------
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# --------------------------
# Smart response function
# --------------------------
def get_response(emotion):
    responses = {
        "Happy": "Keep going! You're doing great 🔥",
        "Sad": "Take a break ❤️ Listen to music",
        "Angry": "Calm down 😌 Try deep breathing",
        "Fear": "Take a deep breath 😮 Stay calm",
        "Disgust": "Try to relax 🤔 Think positive",
        "Surprise": "Wow! That's interesting 😲",
        "Neutral": "Stay focused 👍 Keep going"
    }
    return responses.get(emotion, "Stay focused 👍")

# --------------------------
# File uploader
# --------------------------
uploaded_file = st.file_uploader("Upload an image with a face", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB')

    # Show uploaded image
    st.subheader("📸 Uploaded Image")
    st.image(image, use_column_width=True)

    # Convert to OpenCV format
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect faces
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) == 0:
        st.warning("😕 No face detected!")
    else:
        st.subheader("🧠 Detection Results")
        for i, (x, y, w, h) in enumerate(faces):
            # Simulate emotion detection (random selection)
            emotion = random.choice(emotions)
            response = get_response(emotion)

            # Display face and results
            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(image.crop((x, y, x+w, y+h)), caption=f"Face {i+1}", use_column_width=True)
            with col2:
                st.success(f"**Detected Emotion:** {emotion}")
                st.info(response)

else:
    st.info("👆 Upload an image above to get started!")
