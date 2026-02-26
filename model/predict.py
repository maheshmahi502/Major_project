import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model("final_hybrid_model.keras")

# Constants
IMAGE_HEIGHT, IMAGE_WIDTH = 256, 256
SEQUENCE_LENGTH = 10
CLASSES_LIST = ['Clapping', 'Meet and Split', 'Sitting', 'Standing Still', 'Walking', 'Walking While Reading Book', 'Walking While Using Phone']

# Function to extract frames
def extract_frames(video_path):
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Unable to open video.")
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < SEQUENCE_LENGTH:
        print(f"Warning: Video has only {total_frames} frames, duplicating last frame.")
    
    frame_skip = max(1, total_frames // SEQUENCE_LENGTH) if total_frames >= SEQUENCE_LENGTH else 1
    
    for i in range(SEQUENCE_LENGTH):
        frame_idx = min(i * frame_skip, total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
        frame = frame / 255.0  # Normalize
        frames.append(frame)
    
    cap.release()
    
    while len(frames) < SEQUENCE_LENGTH:
        frames.append(frames[-1])  # Duplicate last frame if needed
    
    return np.array(frames)

# Function to make prediction
def predict_action(video_path):
    frames = extract_frames(video_path)
    if frames is None or len(frames) != SEQUENCE_LENGTH:
        print("Not enough frames detected!")
        return None, None
    
    # Reshape frames for prediction
    input_data = np.expand_dims(frames, axis=0)  # Shape (1, 10, 256, 256, 3)
    
    # Predict
    predictions = model.predict(input_data)
    action = CLASSES_LIST[np.argmax(predictions)]
    confidence = np.max(predictions)
    
    # Display Prediction
    print(f"Detected action: {action} (Confidence: {confidence:.2f})")
    return action, confidence

# Run the prediction
if __name__ == "__main__":
    video_path = r"Human Activity Recognition - Video Dataset\Meet and Split\Meet and Split (1).mp4"
    action, confidence = predict_action(video_path)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if action:
            cv2.putText(frame, f"Action: {action}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('Live Action Detection', frame)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
