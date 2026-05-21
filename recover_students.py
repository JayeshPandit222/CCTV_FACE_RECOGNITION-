import os
import json
import cv2
from app import create_app
from database.db import db
from database.models import Student, FaceEmbedding
from face_recognition.face_recognizer import FaceRecognizer

app = create_app()

def recover():
    with app.app_context():
        recognizer = FaceRecognizer(model_name="ArcFace")
        image_dir = os.path.join("static", "images", "students")
        
        # Get all unique roll numbers from images
        roll_numbers = set([f.split('_')[0] for f in os.listdir(image_dir) if f.endswith('.jpg')])
        
        for roll in roll_numbers:
            # Check if student exists in DB
            student = Student.query.filter_by(rtu_roll_no=roll).first()
            if not student:
                print(f"Recovering missing student: {roll}")
                # Create a placeholder student record
                student = Student(
                    full_name=f"Student {roll}",
                    rtu_roll_no=roll,
                    email=f"{roll}@rtu.ac.in",
                    phone="0000000000",
                    branch="Unknown",
                    semester=1,
                    section="A"
                )
                db.session.add(student)
                db.session.commit()
            
            # Clear old embeddings for this student to prevent duplicates
            FaceEmbedding.query.filter_by(student_id=student.id).delete()
            db.session.commit()
            
            # Regenerate embeddings from images
            count = 0
            for filename in os.listdir(image_dir):
                if filename.startswith(f"{roll}_"):
                    img_path = os.path.join(image_dir, filename)
                    img = cv2.imread(img_path)
                    if img is None: continue
                    
                    emb = recognizer.register_face(img)
                    if emb:
                        fe = FaceEmbedding(student_id=student.id, embedding=json.dumps([float(x) for x in emb]))
                        db.session.add(fe)
                        count += 1
            
            db.session.commit()
            print(f"Generated {count} embeddings for {roll}")

if __name__ == "__main__":
    recover()
