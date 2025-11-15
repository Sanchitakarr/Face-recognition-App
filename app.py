# This is the main file to run: 'streamlit run app.py'
# It creates the web frontend for our face recognizer.

import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
import face_recognition
import face_db  # This imports our other python file

# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="Real-Time Face Recognition",
    page_icon="🙂",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Projects - Real-Time Face Recognition")

# --- Load Face Database ---
# We load the data once at the start
known_face_encodings, known_face_names, known_face_colors, _ = face_db.load_known_faces()

# --- WebRTC Video Streamer ---

class FaceRecTransformer(VideoTransformerBase):
    """
    This class processes video frames from the webcam.
    It finds faces, compares them to the known faces, and draws boxes.
    """
    def __init__(self):
        # We need to load the data *inside* the class for the new thread
        self.known_face_encodings, self.known_face_names, self.known_face_colors, _ = face_db.load_known_faces()

    def transform(self, frame):
        # Convert from streamlit's BGR format to an array
        img = frame.to_ndarray(format="bgr24")

        # --- Fast Processing (1/4 size) ---
        # Resize frame for faster face recognition processing
        small_frame = cv2.resize(img, (0, 0), fx=0.25, fy=0.25)
        # Convert the image from BGR color (which OpenCV uses) to RGB color
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Find all the faces and face encodings in the current frame
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        # --- Compare Faces ---
        for face_encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
            # See if the face is a match for the known face(s)
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            name = "Unknown"
            color = (0, 0, 255) # Red for Unknown

            # If a match was found, find the best one
            if True in matches:
                face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]
                    color = self.known_face_colors[best_match_index]

            # --- Scale and Draw Boxes ---
            # Scale back up face locations
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw a box around the face
            cv2.rectangle(img, (left, top), (right, bottom), color, 2)
            # Draw a label with a name below the face
            cv2.rectangle(img, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(img, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        return img

# Display the main video feed
webrtc_streamer(
    key="face_recognition",
    video_transformer_factory=FaceRecTransformer,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# --- Sidebar UI for Admin Tasks ---
st.sidebar.title("Admin Panel")

# --- Section: Add New Person ---
st.sidebar.header("Add New Person")
# This widget lets the user take a picture
img_file_buffer = st.sidebar.camera_input("Take a picture to register")

if img_file_buffer is not None:
    # To read image file buffer with OpenCV:
    bytes_data = img_file_buffer.getvalue()
    cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
    # Convert from BGR (OpenCV) to RGB (face_recognition)
    rgb_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)

    st.sidebar.image(rgb_img, channels="RGB", use_column_width=True)
    
    # --- Input Form ---
    with st.sidebar.form("add_person_form"):
        new_name = st.text_input("Name")
        new_color = st.selectbox("Frame Color", face_db.get_color_list())
        
        submitted = st.form_submit_button("Add Person")
        
        if submitted:
            if not new_name:
                st.error("Name cannot be empty.")
            else:
                # Register the face
                success, message = face_db.register_new_face(rgb_img, new_name, new_color)
                if success:
                    st.success(message)
                    st.info("Recognition will update in the video feed shortly.")
                    # We don't need to manually refresh, the VideoTransformer will pick it up
                else:
                    st.error(message)

# --- Section: Delete Person ---
st.sidebar.header("Delete Person")
# Get current list of names
_, names_list, _, _ = face_db.load_known_faces()

if not names_list:
    st.sidebar.info("No saved faces to delete.")
else:
    with st.sidebar.form("delete_person_form"):
        name_to_delete = st.selectbox("Select person to delete", options=names_list)
        
        delete_submitted = st.form_submit_button("Delete Person")
        
        if delete_submitted:
            success, message = face_db.delete_known_face(name_to_delete)
            if success:
                st.success(message)
            else:
                st.error(message)

st.sidebar.info("Note: The app will refresh the known faces list periodically. Changes may take a moment to appear in the video stream.")