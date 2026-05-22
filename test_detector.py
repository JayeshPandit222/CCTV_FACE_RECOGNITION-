import cv2
import time
from face_recognition.face_detector import FaceDetector

def test():
    print("Initializing detector...")
    detector = FaceDetector()
    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Failed to open webcam (0). Trying 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("No webcam found.")
            return

    for i in range(10):
        ret, frame = cap.read()
        if not ret:
            print(f"Frame {i}: failed to read")
            continue
            
        t0 = time.time()
        faces = detector.detect(frame)
        t1 = time.time()
        print(f"Frame {i}: shape={frame.shape}, detected {len(faces)} faces in {t1-t0:.3f}s")
        
    cap.release()

if __name__ == "__main__":
    test()
