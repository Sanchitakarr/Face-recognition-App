# This file, 'face_db.py', stores all the logic for managing our known faces.
# It does not run on its own, but 'app.py' will import it.

import pickle
import os
import face_recognition
import numpy as np

# File to store face encodings
ENCODINGS_FILE = "known_faces.pkl"

# Define our set of colors
COLORS = {
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "red": (0, 0, 255),
    "cyan": (255, 255, 0),
    "purple": (255, 0, 255),
    "yellow": (0, 255, 255),
    "white": (255, 255, 255)
}

def get_color_list():
    """Returns the list of color names."""
    return list(COLORS.keys())

def get_bgr_color(color_name):
    """Returns the BGR tuple for a given color name."""
    return COLORS.get(color_name.lower(), (255, 255, 255))

def load_known_faces():
    """
    Loads face data from the pickle file.
    Returns:
        (known_face_encodings, known_face_names, known_face_colors)
    """
    known_face_encodings = []
    known_face_names = []
    known_face_colors = []
    
    known_faces_data = [] # Temp list to hold (name, encoding, color_bgr) tuples

    if os.path.exists(ENCODINGS_FILE):
        try:
            with open(ENCODINGS_FILE, 'rb') as f:
                known_faces_data = pickle.load(f)
            
            # Repopulate lists from the loaded data
            for data in known_faces_data:
                if len(data) == 3: # Ensure data is valid (name, encoding, color_bgr)
                    name, encoding, color_bgr = data
                    known_face_encodings.append(encoding)
                    known_face_names.append(name)
                    known_face_colors.append(color_bgr)
            
            print(f"[INFO] Loaded {len(known_face_encodings)} known faces.")
        except Exception as e:
            print(f"[ERROR] Could not load known faces: {e}")
            known_faces_data = []
            
    return known_face_encodings, known_face_names, known_face_colors, known_faces_data

def register_new_face(image_array, name, color_name):
    """
    Captures a face from a provided image array, asks for info, and saves it.
    - image_array: A NumPy array of the image (from st.camera_input).
    - name: The name of the person.
    - color_name: The name of the color selected.
    """
    
    # Load all existing data
    _, _, _, known_faces_data = load_known_faces()
    
    print(f"\n[REGISTER] Registering {name} with color {color_name}")
    
    # Find face in the provided image
    # Note: The image from st.camera_input is already RGB
    face_locations = face_recognition.face_locations(image_array)
    
    if len(face_locations) == 0:
        msg = "No face found in the image. Please try again."
        print(f"[REGISTER] ERROR: {msg}")
        return False, msg
        
    if len(face_locations) > 1:
        msg = "Multiple faces found. Please ensure only one person is in the photo."
        print(f"[REGISTER] ERROR: {msg}")
        return False, msg
        
    # We found exactly one face
    print("[REGISTER] Face captured successfully.")
    face_encoding = face_recognition.face_encodings(image_array, face_locations)[0]
    
    color_bgr = get_bgr_color(color_name)

    # Add to our in-memory list
    known_faces_data.append((name, face_encoding, color_bgr))
    
    # Save the updated list to disk
    try:
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump(known_faces_data, f)
        msg = f"Successfully added {name}!"
        print(f"[REGISTER] {msg}")
        return True, msg
    except Exception as e:
        msg = f"ERROR: Could not save face data: {e}"
        print(f"[REGISTER] {msg}")
        return False, msg

def delete_known_face(name_to_delete):
    """Asks for a name and removes it from the known faces."""
    
    print(f"\n[DELETE] Attempting to delete {name_to_delete}")
    
    _, _, _, known_faces_data = load_known_faces()
    
    if not known_faces_data:
        print("[DELETE] No faces saved. Nothing to delete.")
        return False, "No faces saved. Nothing to delete."

    original_count = len(known_faces_data)
    # Create a new list excluding the person to delete (case-sensitive)
    known_faces_data = [data for data in known_faces_data if data[0] != name_to_delete]
    
    if len(known_faces_data) < original_count:
        # Save the updated list to disk
        try:
            with open(ENCODINGS_FILE, 'wb') as f:
                pickle.dump(known_faces_data, f)
            msg = f"Successfully deleted {name_to_delete}."
            print(f"[DELETE] {msg}")
            return True, msg
        except Exception as e:
            msg = f"ERROR: Could not save updated face data: {e}"
            print(f"[DELETE] {msg}")
            return False, msg
    else:
        msg = f"No one named '{name_to_delete}' found."
        print(f"[DELETE] {msg}")
        return False, msg