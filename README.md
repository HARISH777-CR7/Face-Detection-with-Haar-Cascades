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

## PROGRAM

### I) Load and Display Images
```python
plt.figure(figsize=(6, 6))
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")
plt.show()
```

### II) Load Haar Cascade Classifiers
```python
# ROI by array slicing (central region; adjust the fractions as needed)
h, w = img.shape
y1, y2 = h // 4, 3 * h // 4
x1, x2 = w // 4, 3 * w // 4
roi = img[y1:y2, x1:x2]

plt.figure(figsize=(6, 6))
plt.imshow(roi, cmap="gray")
plt.title("Extracted ROI")
plt.axis("off")
plt.show()

print("ROI shape:", roi.shape)
```
### III) Perform Face Detection in Images
```python
def detect_face(image, thickness=10):
    face_img = image.copy()
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    faces = get_faces(bgr)
    for f in faces:
        x, y, w, h = [int(round(v)) for v in f[:4]]
        cv2.rectangle(face_img, (x, y), (x + w, y + h), (255, 255, 255), thickness)
    print("Faces found:", len(faces))
    return face_img


result_face = detect_face(img)

plt.figure(figsize=(8, 8))
plt.imshow(result_face, cmap="gray")
plt.title("Face Detection")
plt.axis("off")
plt.show()
```

### IV) Perform Eye Detection in Images
```python
def detect_eyes(image, thickness=10):
    eye_img = image.copy()
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    faces = get_faces(bgr)
    count = 0
    for f in faces:
        face_w = f[2]
        half = max(int(0.14 * face_w), 6)          # half-size of each eye box
        for (ex, ey) in (f[4:6], f[6:8]):           # right eye, left eye landmarks
            cx, cy = int(round(ex)), int(round(ey))
            cv2.rectangle(eye_img, (cx - half, cy - half), (cx + half, cy + half),
                          (255, 255, 255), thickness)
            count += 1
    print("Eyes found:", count)
    return eye_img


result_eyes = detect_eyes(img)

plt.figure(figsize=(8, 8))
plt.imshow(result_eyes, cmap="gray")
plt.title("Eye Detection")
plt.axis("off")
plt.show()
```

### V) Perform Face Detection on Real-Time Webcam Video

```python
def detect_face_video(frame):
    faces = get_faces(frame)
    for f in faces:
        x, y, w, h = [int(round(v)) for v in f[:4]]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(frame, f"Face {f[14]:.2f}", (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check that it is connected and not in use.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from webcam.")
            break

        frame = detect_face_video(frame)
        cv2.imshow("Video Face Detection (Press ESC to exit)", frame)

        if cv2.waitKey(1) & 0xFF == 27:   # ESC key
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
```


## OUTPUT

<img width="485" height="367" alt="download" src="https://github.com/user-attachments/assets/0fd5874e-82e3-4e8c-a992-403a4d377507" />

<img width="485" height="366" alt="download" src="https://github.com/user-attachments/assets/68705ae9-998a-4b9a-ba56-5b72df4636bf" />
<img width="640" height="475" alt="download" src="https://github.com/user-attachments/assets/1dfcbf51-06bd-4344-ac7a-3bfcb8e6e04e" />
<img width="640" height="475" alt="download" src="https://github.com/user-attachments/assets/6499a168-1942-49c7-abe5-561fc3421549" />
<img width="793" height="623" alt="Screenshot 2026-12-05 111333" src="https://github.com/user-attachments/assets/af74415d-a18b-4290-90d5-ba1f9025e376" />
