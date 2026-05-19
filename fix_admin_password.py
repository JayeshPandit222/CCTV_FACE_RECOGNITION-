"""
fix_admin_password.py
Resets the admin password hash directly via SQLAlchemy.
Run once: python fix_admin_password.py
"""
import os
from dotenv import load_dotenv
load_dotenv()

from app import create_app
from database.db import db
from database.models import Admin
from werkzeug.security import generate_password_hash

app = create_app()
with app.app_context():
    admin = Admin.query.filter_by(username="admin").first()
    if admin:
        admin.password_hash = generate_password_hash("Admin@123")
        db.session.commit()
        print(f"[OK] Password reset for admin '{admin.username}'. Login with Admin@123")
    else:
        admin = Admin(
            username="admin",
            email="admin@rtu.ac.in",
            password_hash=generate_password_hash("Admin@123"),
            full_name="System Administrator",
            role="superadmin",
        )
        db.session.add(admin)
        db.session.commit()
        print("[OK] Admin created. Login with admin / Admin@123")
