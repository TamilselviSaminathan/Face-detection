# Face Detection using Haar Cascades with OpenCV and Matplotlib

## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows  

## Program
# Developed by: TAMILSELVI S
# Reg No: 212225040461
```

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Load Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Check cascade files
if face_cascade.empty() or eye_cascade.empty():
    print("Error: Cascade files not loaded!")
    exit()

print("Cascade files loaded successfully!")

# Step 2: Load grayscale image
img = cv2.imread('face.jpg', 0)

if img is None:
    print("Image not found! Check the image path.")
    exit()

# Step 3: Display original image
plt.figure(figsize=(6, 5))
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')
plt.show()


# Step 4: Extract ROI and detect faces
def detect_face(img):
    face_img = img.copy()

    faces = face_cascade.detectMultiScale(
        face_img,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(
            face_img,
            (x, y),
            (x + w, y + h),
            255,
            10
        )

        # Extract Region of Interest
        roi = img[y:y + h, x:x + w]

        plt.figure()
        plt.imshow(roi, cmap='gray')
        plt.title('Extracted Face ROI')
        plt.axis('off')
        plt.show()

    return face_img


# Step 5: Detect eyes
def detect_eyes(img):
    eye_img = img.copy()

    eyes = eye_cascade.detectMultiScale(
        eye_img,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in eyes:
        cv2.rectangle(
            eye_img,
            (x, y),
            (x + w, y + h),
            255,
            10
        )

    return eye_img


# Step 6: Display face and eye detection results
face_result = detect_face(img)
eye_result = detect_eyes(img)

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(img, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(face_result, cmap='gray')
plt.title('Face Detection')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(eye_result, cmap='gray')
plt.title('Eye Detection')
plt.axis('off')

plt.tight_layout()
plt.show()


# Step 7: Real-time face detection using webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not detected!")

else:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Unable to capture video!")
            break

        # Convert frame into grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        # Draw rectangle and label
        for (x, y, w, h) in faces:
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                3
            )

            cv2.putText(
                frame,
                'Face Detected',
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        # Display webcam video
        cv2.imshow('Real-Time Face Detection', frame)

        # Press ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

    # Release camera and close windows
    cap.release()
    cv2.destroyAllWindows()


```
## Output

<img width="1072" height="827" alt="Screenshot 2026-12-01 135634" src="https://github.com/user-attachments/assets/f430d188-de9b-42c3-83f3-1ec6e827a55e" />





## RESULT

Thus to write a Python program using OpenCV to perform the following image manipulations was verified successfully.
