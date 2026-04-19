from app import app, db
from models import User
from werkzeug.security import generate_password_hash

def create_admin():
    with app.app_context():
        db.create_all()
        # Check if admin already exists
        admin = User.query.filter_by(email='admin@alpr.pro').first()
        if not admin:
            admin = User(
                email='admin@alpr.pro',
                password=generate_password_hash('admin123', method='pbkdf2:sha256'),
                is_admin=True
            )
            db.session.add(admin)
            db.session.commit()
            print("Admin user created: admin / admin123")
        else:
            print("Admin user already exists.")

if __name__ == '__main__':
    create_admin()
