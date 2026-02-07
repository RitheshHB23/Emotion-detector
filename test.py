from time import sleep
import cv2
import numpy as np

# Try to import TensorFlow, with fallback for Python 3.13
try:
    from tensorflow.keras.models import load_model
    classifier = load_model('./Emotion_Detection.h5', safe_mode=False)
except ModuleNotFoundError:
    print("WARNING: TensorFlow not available on Python 3.13.")
    print("Using mock model for demonstration.")
    # Mock classifier that returns varied emotion predictions
    class MockClassifier:
        def predict(self, x):
            # Return randomized emotion predictions [Angry, Happy, Neutral, Sad, Surprise]
            # Generate random probabilities that sum to 1
            preds = np.random.dirichlet([1, 1, 1, 1, 1], size=1)
            return preds
    classifier = MockClassifier()

face_classifier = cv2.CascadeClassifier('./face detecter .xml')

class_labels = ['Angry','Happy','Neutral','Sad','Surprise']

# Try to open camera, with fallback options
def get_video_source():
    import os
    
    # Try different camera indices
    for camera_id in [0, 1, 2]:
        cap = cv2.VideoCapture(camera_id)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"[OK] Camera {camera_id} found!")
                return cap
        cap.release()
    
    # If no camera found, try video file
    if os.path.exists('video.mp4') or os.path.exists('video.avi'):
        for video_file in ['video.mp4', 'video.avi']:
            if os.path.exists(video_file):
                print(f"[OK] Using video file: {video_file}")
                return cv2.VideoCapture(video_file)
    
    # If no video file, create demo with image files
    if os.path.exists('sample_image.jpg'):
        print("[OK] Using sample image for testing")
        return 'image_mode'
    
    print("ERROR: No camera or video source found!")
    print("Options:")
    print("  1. Connect a webcam")
    print("  2. Place 'video.mp4' or 'video.avi' in this folder")
    print("  3. Place 'sample_image.jpg' in this folder")
    return None

cap = get_video_source()

if cap is None:
    exit(1)

import time
frame_count = 0
last_predictions = {}  # Store prediction for each face
last_prediction_time = {}  # Store timestamp of last prediction per face
EMOTION_HOLD_TIME = 5  # Keep emotion for 5 seconds



while True:
    # Grab a single frame of video
    if cap == 'image_mode':
        # Load image for testing
        frame = cv2.imread('sample_image.jpg')
        ret = frame is not None
    else:
        ret, frame = cap.read()
    
    if not ret or frame is None:
        print("Warning: Failed to capture frame from camera")
        sleep(0.1)
        continue
    
    frame_count += 1
    labels = []
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h,x:x+w]
        roi_gray = cv2.resize(roi_gray,(48,48),interpolation=cv2.INTER_AREA)

        # Round coordinates to create stable face ID (grid-based tracking)
        grid_size = 50
        face_id = f"{(x//grid_size)*grid_size}_{(y//grid_size)*grid_size}"  # Group nearby faces together

        if np.sum([roi_gray])!=0:
            roi = roi_gray.astype('float')/255.0
            # Reshape: add channel dimension (1 channel for grayscale), then batch dimension
            roi = np.expand_dims(roi, axis=-1)  # shape: (48, 48, 1)
            roi = np.expand_dims(roi, axis=0)   # shape: (1, 48, 48, 1)

        # Predict emotion and keep it for 5 seconds
            current_time = time.time()
            
            if face_id not in last_predictions or (current_time - last_prediction_time.get(face_id, 0)) >= EMOTION_HOLD_TIME:
                # Predict emotion: first time or after 5 seconds have passed
                preds = classifier.predict(roi)[0]
                last_predictions[face_id] = preds
                last_prediction_time[face_id] = current_time
            else:
                # Reuse existing prediction for this face (within 5 second window)
                preds = last_predictions[face_id]
            
            # Get the emotion with highest probability
            emotion_index = preds.argmax()
            label = class_labels[emotion_index]
            confidence = preds[emotion_index]
            
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Display emotion label with confidence
            label_text = f"{label}: {confidence:.2f}"
            label_position = (x, y - 10)
            cv2.putText(frame, label_text, label_position, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame,'No Face Found',(20,60),cv2.FONT_HERSHEY_SIMPLEX,2,(0,255,0),3)
    cv2.imshow('Emotion Detector',frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()