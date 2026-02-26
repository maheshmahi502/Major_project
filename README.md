# Human Behaviour Recognition Based on Multi-Scale CNN-LSTM

A deep learning project that recognizes human activities from video using a hybrid **ResNet50 (CNN) + LSTM** architecture. The system extracts spatial features from individual frames via a pretrained CNN and captures temporal patterns across frames using an LSTM network. A Flask web application provides a user-friendly interface for uploading videos and viewing predictions.

## Recognized Activities

The model classifies videos into **7 activity classes**:

1. Clapping
2. Meet and Split
3. Sitting
4. Standing Still
5. Walking
6. Walking While Reading Book
7. Walking While Using Phone

## Project Structure

```
├── app.py                      # Flask web application (main entry point)
├── req.txt                     # Python dependencies
├── templates/
│   └── index.html              # Web UI (Tailwind CSS)
├── static/
│   └── uploads/                # Uploaded video storage
├── model/
│   ├── model.ipynb             # Training notebook (Jupyter)
│   ├── final_hybrid_model.keras # Trained model weights (Keras format)
│   ├── best_model.h5           # Best checkpoint during training (HDF5)
│   ├── predict.py              # Standalone video prediction script
│   ├── livepredict.py          # Real-time webcam prediction script
│   └── Human Activity Recognition - Video Dataset/
│       └── (sample .mp4 files for each class)
```

## Model Architecture

```
Input (10 frames × 256 × 256 × 3)
    │
    ▼
TimeDistributed(ResNet50) ──── Pretrained on ImageNet, frozen (23.6M params)
    │
    ▼
GlobalAveragePooling2D ──────── Outputs 2048-dim feature vector per frame
    │
    ▼
LSTM (256 units, dropout=0.3) ─ Learns temporal dependencies across frames
    │
    ▼
Dense (128, ReLU) + Dropout(0.3)
    │
    ▼
Dense (7, Softmax) ──────────── Final classification output
```

- **Total Parameters:** ~25.98M (99.11 MB)
- **Trainable Parameters:** ~2.39M (9.13 MB)
- **Non-trainable (ResNet50):** ~23.59M (89.98 MB)
- **Optimizer:** Adam
- **Loss:** Categorical Crossentropy
- **Test Accuracy:** ~59.78%

## Dataset

- **Source:** [Human Activity Recognition - Video Dataset (Kaggle)](https://www.kaggle.com/datasets/sharjeelmazhar/human-activity-recognition-video-dataset)
- **Total Videos:** 385 (55 per class × 7 classes)
- **Split:** 80% Training (308 videos) / 20% Testing (77 videos)
- **Preprocessing:** 10 uniformly sampled frames per video, resized to 256×256, pixel values normalized to [0, 1]

## Prerequisites

- Python 3.10+
- pip

## Installation & Setup

### 1. Clone or download the project

```bash
cd "Human behaviour recognition based on multi scale"
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Linux/Mac
```

### 3. Install dependencies

```bash
pip install flask tensorflow opencv-python numpy
```

> **Note:** `req.txt` contains the full environment dump. For a minimal setup, the above command installs only the required packages. To install everything from `req.txt`, run `pip install -r req.txt`.

## Execution

### Option 1: Web Application (Recommended)

```bash
python app.py
```

- Opens a Flask development server at **http://127.0.0.1:5000**
- Upload any `.mp4` video file through the web interface
- Click **Predict** to get the detected activity and confidence score
- The uploaded video plays back alongside the prediction result

### Option 2: Standalone Video Prediction (CLI)

```bash
cd model
python predict.py
```

- Edit the `video_path` variable in `predict.py` to point to your video file
- Displays the prediction in the terminal and opens a video window with the action label overlay
- Press `q` to close the video window

### Option 3: Live Webcam Prediction

```bash
cd model
python livepredict.py
```

- Uses your default webcam (device 0)
- Continuously captures frames, buffers the last 10, and predicts the action in real time
- Prediction runs on a separate thread for smooth performance
- Press `q` to stop

## How It Works

1. **Frame Extraction** — 10 frames are uniformly sampled from the video based on total frame count
2. **Spatial Feature Extraction** — Each frame is passed through a frozen ResNet50 CNN to extract a 2048-dimensional feature vector
3. **Temporal Learning** — The sequence of 10 feature vectors is fed into an LSTM to capture motion and temporal patterns
4. **Classification** — Fully connected layers map the LSTM output to one of the 7 activity classes via softmax

## Training (Optional)

To retrain the model:

1. Download the full dataset from Kaggle and place it in `model/Human Activity Recognition - Video Dataset/`
2. Open `model/model.ipynb` in Jupyter Notebook
3. Run all cells — training uses EarlyStopping (patience=5) and ModelCheckpoint
4. The trained model is saved as `final_hybrid_model.keras`

## Tech Stack

- **Deep Learning:** TensorFlow / Keras
- **CNN Backbone:** ResNet50 (pretrained on ImageNet)
- **Temporal Model:** LSTM
- **Web Framework:** Flask
- **Frontend:** HTML + Tailwind CSS
- **Video Processing:** OpenCV
