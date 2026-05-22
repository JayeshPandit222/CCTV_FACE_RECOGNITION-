import cv2
from app import create_app, face_detector, face_recognizer

app = create_app()

def test():
    with app.app_context():
        print("Opening webcam...")
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            print("Failed to read frame")
            return
            
        print("Detecting face...")
        faces = face_detector.detect(frame)
        if not faces:
            print("No faces detected!")
            return
            
        print(f"Detected {len(faces)} faces.")
        face = faces[0]
        
        print("Extracting embedding directly using Face object...")
        from insightface.app.common import Face
        import numpy as np
        
        # Create a face object with the full frame, bbox and kps
        face_obj = Face(bbox=np.array([face.x, face.y, face.x+face.w, face.y+face.h]), kps=face.kps)
        
        # Direct recognition on the full frame!
        face_recognizer.app.models['recognition'].get(frame, face_obj)
        emb = face_obj.normed_embedding
        
        print("Embedding:", "Success" if emb is not None else "Failed")
        if emb is not None:
            print("Embedding shape:", emb.shape)

if __name__ == "__main__":
    test()
