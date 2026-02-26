import cv2
import numpy as np
import tensorflow as tf
import threading
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("final_hybrid_model.keras")

# Constants
IMAGE_HEIGHT, IMAGE_WIDTH = 256, 256
SEQUENCE_LENGTH = 10
CLASSES_LIST = ['Clapping', 'Meet and Split', 'Sitting', 'Standing Still', 'Walking', 'Walking While Reading Book', 'Walking While Using Phone']

# Frame buffer
frame_buffer = []
predicted_action = "Detecting..."
confidence_score = 0.0

# Function to preprocess frames
def preprocess_frame(frame):
    frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
    frame = frame / 255.0  # Normalize
    return frame

# Function to predict action in a separate thread
def predict_action():
    global predicted_action, confidence_score
    while True:
        if len(frame_buffer) == SEQUENCE_LENGTH:
            input_data = np.expand_dims(np.array(frame_buffer), axis=0)
            predictions = model.predict(input_data)
            predicted_action = CLASSES_LIST[np.argmax(predictions)]
            confidence_score = np.max(predictions)
            
            # Remove oldest frame for smooth prediction
            frame_buffer.pop(0)

# Start prediction thread
prediction_thread = threading.Thread(target=predict_action, daemon=True)
prediction_thread.start()

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Preprocess and store frame
    processed_frame = preprocess_frame(frame)
    frame_buffer.append(processed_frame)
    
    # Keep only last SEQUENCE_LENGTH frames
    if len(frame_buffer) > SEQUENCE_LENGTH:
        frame_buffer.pop(0)
    
    # Overlay detected action
    cv2.putText(frame, f"Action: {predicted_action} ({confidence_score:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.imshow('Live Action Recognition', frame)
    
    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
