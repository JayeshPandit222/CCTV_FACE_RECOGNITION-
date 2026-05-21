import os
import cv2
import json
from app import create_app, db
from database.models import Student, FaceEmbedding
from face_recognition.face_recognizer import FaceRecognizer

app = create_app()

def migrate():
    with app.app_context():
        # Initialize recognizer
        print("Initializing ArcFace Recognizer...")
        recognizer = FaceRecognizer()

        students = Student.query.all()
        total_migrated = 0

        for student in students:
            print(f"Processing Student: {student.full_name} ({student.rtu_roll_no})")
            old_embeddings = FaceEmbedding.query.filter_by(student_id=student.id).all()
            
            valid_image_paths = []
            for emb in old_embeddings:
                if emb.model_name != "ArcFace":
                    if emb.image_path and os.path.exists(emb.image_path):
                        valid_image_paths.append((emb.image_path, emb.is_primary))
                    # Delete the old, incompatible embedding
                    db.session.delete(emb)
            
            db.session.commit()

            # Generate new embeddings
            for img_path, is_primary in valid_image_paths:
                img = cv2.imread(img_path)
                if img is None:
                    print(f"  -> Skipping missing/bad image: {img_path}")
                    continue
                
                print(f"  -> Extracting ArcFace embedding from {img_path}...")
                new_vector = recognizer.register_face(img, is_cropped=False)
                
                if new_vector:
                    fe = FaceEmbedding(
                        student_id=student.id,
                        embedding=json.dumps(new_vector),
                        image_path=img_path,
                        model_name="ArcFace",
                        is_primary=is_primary
                    )
                    db.session.add(fe)
                    total_migrated += 1
                else:
                    print("  -> Could not detect a clear face in this image for ArcFace.")

            db.session.commit()

        print(f"\nMigration Complete! Successfully generated {total_migrated} new ArcFace embeddings.")
        
        print("Syncing database to Qdrant memory...")
        recognizer.load_embeddings_from_db(app)
        print("Done! The system is now 100% ready.")

if __name__ == "__main__":
    migrate()
