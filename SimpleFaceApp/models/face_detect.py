import cv2
import os

class FaceDetector:
    def __init__(self):
        # Use OpenCV's built-in haarcascade
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"Haarcascade file not found at {cascade_path}")
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
    
    def detect(self, image):
        """
        Detect faces in an image.
        :param image: Input image (BGR format from OpenCV)
        :return: List of faces [x, y, w, h] or None
        """
        if image is None:
            return None

        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        return faces if len(faces) > 0 else None
