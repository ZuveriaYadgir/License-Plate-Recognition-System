import os
from flask import Flask, request, jsonify, send_from_directory, render_template, redirect, url_for, flash, session
from flask_cors import CORS
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from processor import VideoProcessor
from models import db, User, ProcessRecord

app = Flask(__name__, static_folder='web_app/static', template_folder='web_app/templates')

# --- Production Config ---
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'default-dev-key-change-this')
# Use persistent disk for DB on Render if available
db_path = os.environ.get('DATABASE_URL', 'sqlite:///alpr.db')
if db_path.startswith("postgres://"):
    db_path = db_path.replace("postgres://", "postgresql://", 1)
app.config['SQLALCHEMY_DATABASE_URI'] = db_path
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

CORS(app)
db.init_app(app)

login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

# Use persistent storage paths for uploads/results
BASE_DIR = os.environ.get('PERSISTENT_DISK_PATH', '.')
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
RESULTS_FOLDER = os.path.join(BASE_DIR, 'results')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER

# Initialize Processor lazily to save memory on start
_processor = None
def get_processor():
    global _processor
    if _processor is None:
        _processor = VideoProcessor()
    return _processor

progress_data = {}

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Auth Routes ---

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        user = User.query.filter_by(email=email).first()
        if user:
            flash('Email already exists')
            return redirect(url_for('register'))
            
        new_user = User(email=email, 
                        password=generate_password_hash(password, method='pbkdf2:sha256'))
        db.session.add(new_user)
        db.session.commit()
        
        session['reg_email'] = email
        session['reg_password'] = password
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        user = User.query.filter_by(email=email).first()
        
        if not user or not check_password_hash(user.password, password):
            flash('Invalid email or password.')
            return redirect(url_for('login'))
            
        login_user(user)
        return redirect(url_for('index'))
    
    auto_email = session.pop('reg_email', '')
    auto_password = session.pop('reg_password', '')
    return render_template('login.html', auto_email=auto_email, auto_password=auto_password)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# --- App Routes ---

@app.route('/')
@login_required
def index():
    return render_template('index.html', user=current_user)

@app.route('/upload', methods=['POST'])
@login_required
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    file = request.files['video']
    import uuid
    task_id = str(uuid.uuid4())
    input_filename = f"{task_id}_{file.filename}"
    output_filename = f"processed_{task_id}_{file.filename}"
    
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
    output_path = os.path.join(app.config['RESULTS_FOLDER'], output_filename)
    
    file.save(input_path)
    
    def update_progress(p):
        progress_data[task_id] = int(p * 100)
    
    progress_data[task_id] = 0
    try:
        processor = get_processor()
        result_path, detected_plates, error = processor.process_video(input_path, output_path, update_progress)
        
        if error:
            return jsonify({'error': error}), 500
        
        new_record = ProcessRecord(user_id=current_user.id, 
                                   input_filename=input_filename, 
                                   output_filename=output_filename)
        db.session.add(new_record)
        db.session.flush()
        
        from models import DetectedPlate
        for car_id, plate_info in detected_plates.items():
            new_plate = DetectedPlate(
                record_id=new_record.id,
                plate_number=plate_info['text'],
                confidence=float(plate_info['score'])
            )
            db.session.add(new_plate)
            
        db.session.commit()
            
        return jsonify({
            'task_id': task_id,
            'result_url': f'/results/{output_filename}',
            'status': 'complete'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/results/<filename>')
@login_required
def serve_result(filename):
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)

@app.route('/progress/<task_id>')
@login_required
def get_progress(task_id):
    return jsonify({'progress': progress_data.get(task_id, 0)})

# --- Admin Routes ---

@app.route('/admin')
@login_required
def admin():
    if not current_user.is_admin:
        flash("Unauthorized access!")
        return redirect(url_for('index'))
    
    users = User.query.all()
    records = ProcessRecord.query.all()
    return render_template('admin.html', users=users, records=records)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(host='0.0.0.0', port=os.environ.get('PORT', 5001), debug=True)
