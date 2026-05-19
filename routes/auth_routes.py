"""
routes/auth_routes.py  –  Login / Logout
"""

from flask import Blueprint, render_template, redirect, url_for, flash, request
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.security import check_password_hash
from datetime import datetime

from database.db import db
from database.models import Admin

auth_bp = Blueprint("auth", __name__)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard.index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        admin = Admin.query.filter_by(username=username, is_active=True).first()
        if admin and check_password_hash(admin.password_hash, password):
            login_user(admin, remember=remember)
            admin.last_login = datetime.utcnow()
            db.session.commit()
            next_page = request.args.get("next")
            flash(f"Welcome back, {admin.full_name}!", "success")
            return redirect(next_page or url_for("dashboard.index"))
        else:
            flash("Invalid username or password.", "danger")

    return render_template("auth/login.html")


@auth_bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))
