import os
import json
import cv2
import numpy as np
from app import create_app
from database.db import db
from database.models import Student, FaceEmbedding
from face_recognition.face_recognizer import FaceRecognizer

app = create_app()

def regenerate():
    with app.app_context():
        recognizer = FaceRecognizer(model_name="ArcFace")
        
        # Clear all existing embeddings from DB because they are invalid
        FaceEmbedding.query.delete()
        db.session.commit()
        print("Deleted old embeddings.")

        students = Student.query.all()
        for student in students:
            print(f"Regenerating for {student.rtu_roll_no}...")
            
            # Find all images for this student
            image_dir = os.path.join("static", "images", "students")
            count = 0
            for filename in os.listdir(image_dir):
                if filename.startswith(f"{student.rtu_roll_no}_"):
                    img_path = os.path.join(image_dir, filename)
                    img = cv2.imread(img_path)
                    if img is None: continue
                    
                    try:
                        emb = recognizer.register_face(img, is_cropped=False)
                        if emb:
                            fe = FaceEmbedding(student_id=student.id, embedding=json.dumps([float(x) for x in emb]))
                            db.session.add(fe)
                            count += 1
                    except Exception as e:
                        print(f"Skipping bad image {img_path}: {e}")
            
            db.session.commit()
            print(f"  -> Generated {count} ArcFace embeddings for {student.rtu_roll_no}.")

if __name__ == "__main__":
    regenerate()
