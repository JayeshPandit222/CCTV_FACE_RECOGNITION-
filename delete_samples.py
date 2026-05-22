import os
from app import create_app, db
from database.models import Student, FaceEmbedding

app = create_app()
with app.app_context():
    s = Student.query.filter(Student.full_name.ilike('%krishna gupta%')).first()
    if not s:
        print("Student not found")
        exit()
        
    embs = FaceEmbedding.query.filter_by(student_id=s.id).all()
    deleted = 0
    for e in embs:
        if e.image_path and os.path.exists(e.image_path):
            try:
                os.remove(e.image_path)
            except Exception as ex:
                print(f"Error deleting file {e.image_path}: {ex}")
        db.session.delete(e)
        deleted += 1
        
    # Also reload embeddings into qdrant memory
    db.session.commit()
    from app import face_recognizer
    face_recognizer.load_embeddings_from_db(app)
    
    print(f"Deleted {deleted} face samples for {s.full_name} and synced with DB.")
