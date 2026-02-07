 
# Emotion Detection System

A real-time emotion detection system that identifies facial emotions using computer vision and deep learning. The system detects faces in video streams and classifies emotions into five categories: Angry, Happy, Neutral, Sad, and Surprise.

## Features

**Real-time Face Detection** - Detects multiple faces in video stream simultaneously  
**Emotion Classification** - Classifies detected faces into 5 emotion categories  
**Stable Predictions** - Holds emotion predictions for 5 seconds for stable display  
**Confidence Scores** - Shows confidence percentage for each emotion prediction  
**Multiple Input Sources** - Supports webcam, video files, and image files  
**Grid-based Face Tracking** - Maintains consistent emotion for same person  

## Supported Emotions

-  **Angry**
-  **Happy**
-  **Neutral**
-  **Sad**
-  **Surprise**

## Requirements

- Python 3.10 or higher (TensorFlow support)
- OpenCV (cv2)
- NumPy
- TensorFlow / Keras (for real model loading)

> **Note:** Python 3.13 doesn't have official TensorFlow support yet. For Python 3.13, the system uses a mock classifier for demonstration.

### Option 1: Run with Webcam

```bash
python test.py
```

**Requirements:**
- Connected USB webcam or built-in camera

### Option 2: Run with Video File

Place a video file in the project folder and run:
```bash
python test.py
```

Supported formats: `video.mp4`, `video.avi`

### Option 3: Run with Image File

Place an image file in the project folder and run:
```bash
python test.py
```

Image file name: `sample_image.jpg`

### Controls

- **q** - Quit the application
- **ESC** - Exit (alternative)

## How It Works

1. **Face Detection** - Uses Haar Cascade classifier to detect faces in each frame
2. **Face Preprocessing** - Converts face region to 48×48 grayscale image
3. **Emotion Prediction** - Passes processed face to trained neural network
4. **Prediction Caching** - Holds prediction for 5 seconds using grid-based face tracking
5. **Display** - Shows emotion label with confidence score on video output

### Prediction Hold Time

- Each detected face gets a unique grid-based ID
- Emotion prediction updates every 5 seconds
- This prevents rapid flickering and provides stable emotion display

## Output

The application displays:
- Real-time video feed with face rectangles
- Emotion label above each detected face
- Confidence score (0.00 - 1.00)
- Example: `Happy: 0.85`

```
[Video Window]
┌─────────────────┐
│  Happy: 0.85    │
│  ┌───────────┐  │
│  │  Face     │  │
│  └───────────┘  │
└─────────────────┘
```

 
## Performance Tips

- **Better lighting** improves face detection accuracy
- **Closer distance** to camera (30-60cm) provides best results
- **Clear face** without obstructions improves predictions
- Ensure camera has **good quality** for accurate emotion classification

## Model Information

- **Model Type:** Convolutional Neural Network (CNN)
- **Input Size:** 48×48 grayscale images
- **Output Classes:** 5 emotions
- **File:** `Emotion_Detection.h5`
 

## Credits

- **Face Detection:** Haar Cascade Classifier (OpenCV)
- **Emotion Model:** Deep Learning CNN
- **Libraries:** TensorFlow, OpenCV, NumPy

## License

This project is provided as-is for educational and research purposes.


**Made with ❤️ for emotion recognition**

Last Updated: February 7, 2026
