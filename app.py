import matplotlib
matplotlib.use('Agg')
from flask import Flask, render_template, request, jsonify, send_file, redirect, url_for, flash, session, send_from_directory
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import random
import math
import logging
import os
import sys
import pickle
from datetime import datetime
from zoneinfo import ZoneInfo
import pdfkit
import jinja2
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
import csv
from io import StringIO
import shutil
import smtplib
from email.message import EmailMessage
import requests
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy import func
import matplotlib.pyplot as plt
import io, base64

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Print Python executable and version info
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")

# PDFKit configuration
ON_RENDER = os.environ.get("RENDER", False)
if ON_RENDER:
    WKHTMLTOPDF_PATH = '/usr/bin/wkhtmltopdf'
    pdfkit_config = pdfkit.configuration(wkhtmltopdf=WKHTMLTOPDF_PATH)
else:
    WKHTMLTOPDF_PATH = r'C:\Users\LENOVO\OneDrive\Desktop\wkhtmltopdf\bin\wkhtmltopdf.exe'
    pdfkit_config = pdfkit.configuration(wkhtmltopdf=WKHTMLTOPDF_PATH)

app = Flask(__name__)
app.debug = True
app.secret_key = 'your_secret_key_here'  # Required for session management

# Database configuration
import os
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'postgresql://neondb_owner:npg_8RuYX2oHxFBA@ep-summer-dew-a103lngb-pooler.ap-southeast-1.aws.neon.tech/neondb')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# User model
class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.Text)
    is_admin = db.Column(db.Boolean, default=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

# Diagnosis model
class Diagnosis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    patient_name = db.Column(db.String(120))
    age = db.Column(db.Integer)
    gender = db.Column(db.String(20))
    disease = db.Column(db.String(120))
    date = db.Column(db.DateTime, default=datetime.utcnow)
    symptoms = db.Column(db.Text)  # Store as comma-separated string or JSON

    user = db.relationship('User', backref=db.backref('diagnoses', lazy=True))

# Create database tables
with app.app_context():
    # Only create tables if they don't exist
    db.create_all()  # Create tables with new schema
    # Don't drop tables on every run - this causes data loss
    # db.drop_all()  # Drop all existing tables

# Global variables to store model and data
X = None
model = None
symptoms_list = None
disease_classes = None

# Create necessary directories if they don't exist
if not os.path.exists('reports'):
    os.makedirs('reports')
    
if not os.path.exists('static'):
    os.makedirs('static')

# Email configuration (set these as environment variables in Render)
SMTP_SERVER = os.environ.get('SMTP_SERVER')
SMTP_PORT = int(os.environ.get('SMTP_PORT', 587))
SMTP_USERNAME = os.environ.get('SMTP_USERNAME')
SMTP_PASSWORD = os.environ.get('SMTP_PASSWORD')
EMAIL_FROM = os.environ.get('EMAIL_FROM')

# SendGrid API configuration (alternative to SMTP)
SENDGRID_API_KEY = os.environ.get('SENDGRID_API_KEY')
SENDGRID_FROM_EMAIL = os.environ.get('SENDGRID_FROM_EMAIL', EMAIL_FROM)

# Check if email configuration is complete
def is_email_configured():
    """Check if email is configured via SMTP or SendGrid"""
    # Check SendGrid first (preferred for hosting platforms)
    if SENDGRID_API_KEY and SENDGRID_FROM_EMAIL:
        return True
    
    # Fallback to SMTP
    required_vars = ['SMTP_SERVER', 'SMTP_USERNAME', 'SMTP_PASSWORD', 'EMAIL_FROM']
    missing_vars = [var for var in required_vars if not os.environ.get(var)]
    if missing_vars:
        logger.warning(f"Missing email configuration: {', '.join(missing_vars)}")
        return False
    return True

def send_email_via_sendgrid(to_email, subject, content, attachment_path=None):
    """Send email using SendGrid API"""
    try:
        url = "https://api.sendgrid.com/v3/mail/send"
        
        # Prepare email data
        email_data = {
            "personalizations": [{
                "to": [{"email": to_email}],
                "subject": subject
            }],
            "from": {"email": SENDGRID_FROM_EMAIL},
            "content": [{
                "type": "text/plain",
                "value": content
            }]
        }
        
        # Add attachment if provided
        if attachment_path and os.path.exists(attachment_path):
            with open(attachment_path, 'rb') as f:
                attachment_data = base64.b64encode(f.read()).decode()
                email_data["attachments"] = [{
                    "content": attachment_data,
                    "filename": os.path.basename(attachment_path),
                    "type": "application/pdf" if attachment_path.endswith('.pdf') else "text/html"
                }]
        
        headers = {
            "Authorization": f"Bearer {SENDGRID_API_KEY}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(url, json=email_data, headers=headers)
        
        if response.status_code == 202:
            logger.info(f"Email sent successfully via SendGrid to {to_email}")
            return True
        else:
            logger.error(f"SendGrid API error: {response.status_code} - {response.text}")
            return False
            
    except Exception as e:
        logger.error(f"SendGrid error: {e}")
        return False

def load_or_train_model():
    global X, model, symptoms_list, disease_classes
    
    try:
        # Check if we have a saved model
        if os.path.exists('model.pkl') and os.path.exists('data.pkl'):
            print("Loading saved model and data...")
            try:
                with open('model.pkl', 'rb') as f:
                    model = pickle.load(f)
                with open('data.pkl', 'rb') as f:
                    X = pickle.load(f)
                symptoms_list = list(X.columns)
                # Get disease classes from the model
                disease_classes = model.classes_
                print("Model and data loaded successfully")
                return True
            except Exception as e:
                print(f"Error loading model: {str(e)}")
                print("Will train a new model...")
        
        print("Training new model...")
        # Check if Training.csv exists
        if not os.path.exists('Training.csv'):
            print("ERROR: Training.csv file not found!")
            print("Please make sure the file is in the correct directory.")
            return False
            
        # Load the dataset
        df = pd.read_csv('Training.csv')
        if 'prognosis' not in df.columns:
            print("ERROR: 'prognosis' column not found in Training.csv!")
            print("Please check the format of your training data.")
            return False
            
        X = df.iloc[:, :-1]
        y = df['prognosis']
        symptoms_list = list(X.columns)
        
        # Train the model
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = MultinomialNB()
        model.fit(X_train, y_train)
        
        # Print model accuracy
        y_pred = model.predict(X_test)
        accuracy = np.mean(y_pred == y_test)
        print(f"Model accuracy: {accuracy:.4f}")
        
        # Store disease classes
        disease_classes = model.classes_
        
        # Save the model and data
        with open('model.pkl', 'wb') as f:
            pickle.dump(model, f)
        with open('data.pkl', 'wb') as f:
            pickle.dump(X, f)
        print("Model trained and saved successfully")
        return True
    except Exception as e:
        print(f"Error in model training/loading: {str(e)}")
        return False

def generate_report(patient_name, age, gender, symptoms, predictions):
    timestamp = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%Y%m%d_%H%M%S")
    report_id = f"REPORT_{timestamp}"
    
    # Load the report template
    template_loader = jinja2.FileSystemLoader('templates')
    template_env = jinja2.Environment(loader=template_loader)
    template = template_env.get_template('report_template.html')
    
    # Prepare the report data
    india_time = datetime.now(ZoneInfo("Asia/Kolkata"))
    report_data = {
        'report_id': report_id,
        'date': india_time.strftime("%Y-%m-%d"),
        'time': india_time.strftime("%H:%M"),
        'patient_name': patient_name,
        'age': age,
        'gender': gender,
        'symptoms': symptoms,
        'predictions': predictions
    }
    
    # Render the HTML
    html_out = template.render(report_data)
    
    # Save HTML file as fallback
    html_path = f"reports/{report_id}.html"
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_out)
    
    # Try to generate PDF if configuration is available
    pdf_path = f"reports/{report_id}.pdf"
    if pdfkit_config:
        try:
            pdfkit.from_string(html_out, pdf_path, configuration=pdfkit_config, options={
                'page-size': 'A4',
                'margin-top': '0.75in',
                'margin-right': '0.75in',
                'margin-bottom': '0.75in',
                'margin-left': '0.75in',
                'encoding': "UTF-8",
                'no-outline': None
            })
            logger.info(f"PDF report generated successfully: {pdf_path}")
        except Exception as e:
            logger.error(f"Error generating PDF: {str(e)}")
            logger.info(f"Falling back to HTML report: {html_path}")
            return report_id
    else:
        logger.info(f"PDF generation skipped, using HTML report: {html_path}")
    
    return report_id

# Initialize model and data
load_or_train_model()

# Create the admin user if it doesn't exist
def create_admin():
    with app.app_context():
        admin = User.query.filter_by(username='admin').first()
        if not admin:
            admin = User(
                username='admin',
                email='admin@system.com',
                is_admin=True
            )
            admin.set_password('admin123')
            db.session.add(admin)
            db.session.commit()
            print("Admin user created successfully")

# Admin required decorator
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('user_id'):
            flash('Please log in first.', 'error')
            return redirect(url_for('login'))
        
        user = User.query.get(session['user_id'])
        if not user or not user.is_admin:
            flash('Admin access required.', 'error')
            return redirect(url_for('home'))
            
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if model is loaded
        if model is None or X is None or symptoms_list is None:
            logger.error("Model not loaded properly. X, model or symptoms_list is None.")
            return jsonify({
                'status': 'error',
                'message': 'System not initialized properly. Please restart the application.'
            }), 500
        
        # Get data from the request
        data = request.json
        if not data:
            return jsonify({
                'status': 'error',
                'message': 'No data provided in request'
            }), 400
            
        symptoms = data.get('symptoms', [])
        if not symptoms:
            return jsonify({
                'status': 'error',
                'message': 'No symptoms provided'
            }), 400
            
        patient_info = data.get('patient_info', {})
        name = patient_info.get('name', '').strip()
        age = patient_info.get('age', '').strip()
        gender = patient_info.get('gender', '').strip()
        email = patient_info.get('email', '').strip()
        if not name or not age or not gender or not email:
            return jsonify({
                'status': 'error',
                'message': 'Name, Age, Gender, and Email are required.'
            }), 400
        
        # Create input vector
        input_vector = np.zeros(len(X.columns))
        found_symptoms = False
        for symptom in symptoms:
            if symptom in X.columns:
                input_vector[X.columns.get_loc(symptom)] = 1
                found_symptoms = True
                
        if not found_symptoms:
            return jsonify({
                'status': 'error',
                'message': 'None of the provided symptoms were recognized by the system'
            }), 400
        
        # Make prediction and get all probabilities
        probabilities = model.predict_proba([input_vector])[0]
        
        # Create list of diseases and their probabilities
        predictions = []
        for disease, prob in zip(disease_classes, probabilities):
            if prob > 0.01:  # Only include diseases with >1% probability
                predictions.append({
                    'disease': disease,
                    'probability': float(prob)
                })
        
        # Sort by probability in descending order
        predictions.sort(key=lambda x: x['probability'], reverse=True)
        
        if not predictions:
            return jsonify({
                'status': 'warning',
                'message': 'No significant disease matches found for the given symptoms',
                'predictions': []
            })
        
        # Save diagnosis to database
        try:
            # Get top disease (highest probability)
            top_disease = predictions[0]['disease'] if predictions else None
            # Find user if logged in
            user_id = session.get('user_id') if 'user_id' in session else None
            diagnosis = Diagnosis(
                user_id=user_id,
                patient_name=name,
                age=int(age) if age else None,
                gender=gender,
                disease=top_disease,
                symptoms=','.join(symptoms),
                date=datetime.utcnow()
            )
            db.session.add(diagnosis)
            db.session.commit()
        except SQLAlchemyError as e:
            logger.error(f"Error saving diagnosis: {str(e)}")
        
        # Generate report if patient info is provided
        report_id = None
        if patient_info:
            try:
                report_id = generate_report(
                    name,
                    age,
                    gender,
                    symptoms,
                    predictions
                )
            except Exception as e:
                logger.error(f"Error generating report: {str(e)}")
                # Continue without report if it fails
        
        return jsonify({
            'predictions': predictions,
            'report_id': report_id,
            'status': 'success'
        })
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/symptoms')
def get_symptoms():
    try:
        if symptoms_list is None or len(symptoms_list) == 0:
            logger.error("Symptoms list is not available")
            return jsonify([])
            
        return jsonify(symptoms_list)
    except Exception as e:
        logger.error(f"Error getting symptoms: {str(e)}")
        return jsonify([]), 500

@app.route('/download_report/<report_id>')
def download_report(report_id):
    try:
        # First try to get PDF
        pdf_path = f"reports/{report_id}.pdf"
        html_path = f"reports/{report_id}.html"
        
        logger.info(f"Attempting to download report: {report_id}")
        logger.info(f"Checking PDF path: {pdf_path}")
        logger.info(f"Checking HTML path: {html_path}")
        
        if os.path.exists(pdf_path):
            logger.info(f"PDF report found, serving: {pdf_path}")
            return send_file(pdf_path, as_attachment=True, download_name=f"Report_{report_id}.pdf")
        elif os.path.exists(html_path):
            logger.info(f"HTML report found, serving: {html_path}")
            return send_file(html_path, as_attachment=True, download_name=f"Report_{report_id}.html")
        else:
            logger.error(f"Report not found for ID: {report_id}")
            # Check if reports directory exists
            if not os.path.exists('reports'):
                logger.error("Reports directory does not exist!")
                return jsonify({
                    'status': 'error',
                    'message': 'Reports directory does not exist'
                }), 500
                
            # List available reports for debugging
            available_reports = os.listdir('reports')
            logger.info(f"Available reports: {available_reports}")
            
            return jsonify({
                'status': 'error',
                'message': 'Report not found'
            }), 404
    except Exception as e:
        logger.error(f"Error in download_report: {str(e)}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        # Validation
        if not all([username, email, password, confirm_password]):
            flash('All fields are required', 'error')
            return render_template('register.html')

        if password != confirm_password:
            flash('Passwords do not match', 'error')
            return render_template('register.html')

        # Check if user already exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'error')
            return render_template('register.html')

        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'error')
            return render_template('register.html')

        # Create new user
        user = User(username=username, email=email)
        user.set_password(password)
        
        try:
            db.session.add(user)
            db.session.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash('An error occurred during registration', 'error')
            return render_template('register.html')

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        if not username or not password:
            flash('Please enter both username and password', 'error')
            return render_template('login.html')

        user = User.query.filter_by(username=username).first()

        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login successful!', 'success')
            
            # Redirect admin users to admin dashboard
            if user.is_admin:
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password', 'error')
            return render_template('login.html')

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    flash('You have been logged out', 'success')
    return redirect(url_for('home'))

@app.route('/admin')
@admin_required
def admin_dashboard():
    try:
        # Get count of users
        users_count = User.query.count()
        
        # Get available symptoms count
        symptoms_count = len(symptoms_list) if symptoms_list else 0
        
        # Check if model is loaded
        model_loaded = model is not None
        
        # Try to get model modification time
        last_model_update = "Unknown"
        if os.path.exists('model.pkl'):
            mod_time = os.path.getmtime('model.pkl')
            last_model_update = datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d %H:%M:%S')
        
        # Analytics for dashboard
        diagnoses_count = Diagnosis.query.count()
        # Most common diseases
        common_diseases = db.session.query(Diagnosis.disease, func.count(Diagnosis.disease)).group_by(Diagnosis.disease).order_by(func.count(Diagnosis.disease).desc()).limit(5).all()
        # User demographics (age/gender)
        gender_counts = db.session.query(Diagnosis.gender, func.count(Diagnosis.gender)).group_by(Diagnosis.gender).all()
        age_groups = db.session.query(
            ((Diagnosis.age/10).cast(db.Integer)*10).label('age_group'),
            func.count(Diagnosis.id)
        ).group_by('age_group').order_by('age_group').all()
        patient_details = Diagnosis.query.order_by(Diagnosis.date.desc()).limit(20).all()
        return render_template('admin/dashboard.html',
                              users_count=users_count,
                              symptoms_count=symptoms_count,
                              model_loaded=model_loaded,
                              last_model_update=last_model_update,
                              diagnoses_count=diagnoses_count,
                              common_diseases=common_diseases,
                              gender_counts=gender_counts,
                              age_groups=age_groups,
                              patient_details=patient_details)
    except Exception as e:
        logger.error(f"Error rendering admin dashboard: {str(e)}")
        # Create a basic fallback template in case the admin template is missing
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Admin Dashboard</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <div class="container mt-5">
                <div class="alert alert-warning">
                    <h4>Admin Dashboard Error</h4>
                    <p>There was an error loading the admin dashboard template: {str(e)}</p>
                    <p>Make sure the admin templates are properly installed.</p>
                </div>
                <div class="mt-3">
                    <a href="/" class="btn btn-primary">Back to Home</a>
                </div>
            </div>
        </body>
        </html>
        """

@app.route('/admin/symptoms', methods=['GET', 'POST'])
@admin_required
def manage_symptoms():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file uploaded', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(request.url)
        
        if file and file.filename.endswith('.csv'):
            try:
                # Read the CSV file
                stream = StringIO(file.stream.read().decode("UTF8"), newline=None)
                csv_input = csv.reader(stream)
                
                # Update symptoms list
                global symptoms_list
                symptoms_list = [row[0] for row in csv_input if row]  # Assuming one symptom per row
                
                # Save to a file
                with open('symptoms.csv', 'w', newline='') as f:
                    writer = csv.writer(f)
                    for symptom in symptoms_list:
                        writer.writerow([symptom])
                
                flash('Symptoms updated successfully', 'success')
            except Exception as e:
                flash(f'Error updating symptoms: {str(e)}', 'error')
        else:
            flash('Please upload a CSV file', 'error')
            
    return render_template('admin/symptoms.html', symptoms=symptoms_list)

@app.route('/admin/diseases', methods=['GET', 'POST'])
@admin_required
def manage_diseases():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file uploaded', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(request.url)
        
        if file and file.filename.endswith('.csv'):
            try:
                # Save the new training data
                file.save('Training.csv')
                
                # Retrain the model
                load_or_train_model()
                
                flash('Disease dataset updated and model retrained successfully', 'success')
            except Exception as e:
                flash(f'Error updating disease dataset: {str(e)}', 'error')
        else:
            flash('Please upload a CSV file', 'error')
            
    return render_template('admin/diseases.html', diseases=list(disease_classes) if disease_classes is not None else [])

@app.route('/admin/users')
@admin_required
def manage_users():
    users = User.query.all()
    return render_template('admin/users.html', users=users)

@app.route('/admin/user/delete/<int:user_id>', methods=['POST'])
@admin_required
def delete_user(user_id):
    if session.get('user_id') == user_id:
        flash('Cannot delete your own account', 'error')
        return redirect(url_for('manage_users'))
        
    user = User.query.get_or_404(user_id)
    db.session.delete(user)
    db.session.commit()
    flash('User deleted successfully', 'success')
    return redirect(url_for('manage_users'))

@app.route('/admin/model', methods=['GET', 'POST'])
@admin_required
def model_management():
    """
    Route to handle model management operations
    """
    global model, data
    
    model_status = model is not None
    model_file_exists = os.path.exists('model.pkl')
    data_file_exists = os.path.exists('data.pkl')
    
    # Get model info
    model_info = {
        'file_exists': model_file_exists,
        'file_size': os.path.getsize('model.pkl') if model_file_exists else 0,
        'last_modified': datetime.fromtimestamp(os.path.getmtime('model.pkl')).strftime('%Y-%m-%d %H:%M:%S') if model_file_exists else 'N/A',
        'loaded': model is not None
    }
    
    # Handle form submission for model operations
    if request.method == 'POST':
        action = request.form.get('action')
        
        if action == 'reload':
            try:
                # Reload the model
                model, data = None, None
                load_or_train_model()
                flash('Model reloaded successfully', 'success')
            except Exception as e:
                flash(f'Error reloading model: {str(e)}', 'error')
        
        elif action == 'retrain':
            try:
                # Retrain the model
                load_or_train_model(force_retrain=True)
                flash('Model retrained successfully', 'success')
            except Exception as e:
                flash(f'Error retraining model: {str(e)}', 'error')
        
        elif action == 'backup':
            try:
                # Create a backup of the model
                backup_path = f'backups/model_{datetime.now().strftime("%Y%m%d%H%M%S")}.pkl'
                os.makedirs('backups', exist_ok=True)
                shutil.copy('model.pkl', backup_path)
                flash(f'Model backup created at {backup_path}', 'success')
            except Exception as e:
                flash(f'Error creating backup: {str(e)}', 'error')
                
        return redirect(url_for('model_management'))
        
    return render_template('admin/model_management.html', model_info=model_info)

@app.route('/admin/settings', methods=['GET', 'POST'])
@admin_required
def admin_settings():
    """
    Route to handle admin settings
    """
    # For now, just redirect to admin dashboard
    # In the future, implement settings functionality
    flash('Settings functionality is not yet implemented', 'info')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/analytics_report')
@admin_required
def analytics_report():
    from datetime import datetime
    india_time = datetime.now(ZoneInfo("Asia/Kolkata"))
    # Gather analytics data (same as dashboard)
    users_count = User.query.count()
    symptoms_count = len(symptoms_list) if symptoms_list else 0
    model_loaded = model is not None
    last_model_update = "Unknown"
    if os.path.exists('model.pkl'):
        mod_time = os.path.getmtime('model.pkl')
        last_model_update = datetime.fromtimestamp(mod_time).strftime('%Y-%m-%d %H:%M:%S')
    diagnoses_count = Diagnosis.query.count()
    from sqlalchemy import func
    common_diseases = db.session.query(Diagnosis.disease, func.count(Diagnosis.disease)).group_by(Diagnosis.disease).order_by(func.count(Diagnosis.disease).desc()).limit(5).all()
    gender_counts = db.session.query(Diagnosis.gender, func.count(Diagnosis.gender)).group_by(Diagnosis.gender).all()
    age_groups = db.session.query(
        ((Diagnosis.age/10).cast(db.Integer)*10).label('age_group'),
        func.count(Diagnosis.id)
    ).group_by('age_group').order_by('age_group').all()
    patient_details = Diagnosis.query.order_by(Diagnosis.date.desc()).limit(20).all()
    # Most Common Diseases Bar Chart
    print("[DEBUG] common_diseases:", common_diseases)
    disease_labels = [d[0] for d in common_diseases]
    disease_counts = [d[1] for d in common_diseases]
    print("[DEBUG] disease_labels:", disease_labels)
    print("[DEBUG] disease_counts:", disease_counts)
    plt.figure(figsize=(12,6))
    plt.bar(disease_labels, disease_counts, color='#4158D0')
    plt.title('Most Common Diseases')
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    disease_chart = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    # Gender Pie Chart
    print("[DEBUG] gender_counts:", gender_counts)
    gender_labels = [g[0] or 'Unknown' for g in gender_counts]
    gender_vals = [g[1] for g in gender_counts]
    print("[DEBUG] gender_labels:", gender_labels)
    print("[DEBUG] gender_vals:", gender_vals)
    plt.figure(figsize=(9,9))
    plt.pie(gender_vals, labels=gender_labels, autopct='%1.1f%%', colors=['#C850C0','#4158D0','#FFD700'])
    plt.title('Gender Distribution')
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    gender_chart = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    # Age Groups Bar Chart
    print("[DEBUG] age_groups:", age_groups)
    age_labels = [f"{a[0]}-{a[0]+9}" for a in age_groups]
    age_counts = [a[1] for a in age_groups]
    print("[DEBUG] age_labels:", age_labels)
    print("[DEBUG] age_counts:", age_counts)
    plt.figure(figsize=(12,6))
    plt.bar(age_labels, age_counts, color='#C850C0')
    plt.title('Age Groups')
    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    age_chart = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()
    # Pass chart images to template
    html = render_template('admin/analytics_report.html',
        date=india_time.strftime("%Y-%m-%d"),
        time=india_time.strftime("%H:%M"),
        users_count=users_count,
        symptoms_count=symptoms_count,
        model_loaded=model_loaded,
        last_model_update=last_model_update,
        diagnoses_count=diagnoses_count,
        common_diseases=common_diseases,
        gender_counts=gender_counts,
        age_groups=age_groups,
        patient_details=patient_details,
        disease_chart=disease_chart,
        gender_chart=gender_chart,
        age_chart=age_chart
    )
    # Generate PDF
    pdf_path = f"reports/ADMIN_ANALYTICS_{india_time.strftime('%Y%m%d_%H%M%S')}.pdf"
    if pdfkit_config:
        try:
            pdfkit.from_string(html, pdf_path, configuration=pdfkit_config, options={
                'page-size': 'A4',
                'margin-top': '0.75in',
                'margin-right': '0.75in',
                'margin-bottom': '0.75in',
                'margin-left': '0.75in',
                'encoding': "UTF-8",
                'no-outline': None
            })
            return send_file(pdf_path, as_attachment=True, download_name=os.path.basename(pdf_path))
        except Exception as e:
            logger.error(f"Error generating analytics PDF: {str(e)}")
    # Fallback: return HTML
    return html

# Add route to serve static files if needed
@app.route('/static/<path:filename>')
def static_files(filename):
    try:
        return send_from_directory('static', filename)
    except Exception as e:
        logger.error(f"Error serving static file {filename}: {str(e)}")
        return "File not found", 404

def send_report_email(to_email, report_id):
    """Send diagnosis report via email"""
    # Check if email is configured
    if not is_email_configured():
        logger.error("Email configuration is incomplete. Please set SendGrid API key or SMTP environment variables.")
        return False
    
    pdf_path = f"reports/{report_id}.pdf"
    html_path = f"reports/{report_id}.html"
    
    # Check if report file exists
    if not os.path.exists(pdf_path) and not os.path.exists(html_path):
        logger.error(f"Report file not found for ID: {report_id}")
        return False
    
    # Try SendGrid first (preferred for hosting platforms)
    if SENDGRID_API_KEY and SENDGRID_FROM_EMAIL:
        logger.info("Attempting to send email via SendGrid API")
        attachment_path = pdf_path if os.path.exists(pdf_path) else html_path
        return send_email_via_sendgrid(
            to_email=to_email,
            subject='Your Medical Diagnosis Report',
            content='Please find your medical diagnosis report attached.',
            attachment_path=attachment_path
        )
    
    # Fallback to SMTP
    logger.info("Attempting to send email via SMTP")
    try:
        msg = EmailMessage()
        msg['Subject'] = 'Your Medical Diagnosis Report'
        msg['From'] = EMAIL_FROM
        msg['To'] = to_email
        msg.set_content('Please find your medical diagnosis report attached.')
        
        # Attach PDF if available, else HTML
        if os.path.exists(pdf_path):
            with open(pdf_path, 'rb') as f:
                msg.add_attachment(f.read(), maintype='application', subtype='pdf', filename=f'Report_{report_id}.pdf')
        elif os.path.exists(html_path):
            with open(html_path, 'rb') as f:
                msg.add_attachment(f.read(), maintype='text', subtype='html', filename=f'Report_{report_id}.html')
        
        # Send email
        if SMTP_PORT == 465:
            # Use SSL for port 465
            with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT) as server:
                server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        else:
            # Use TLS for port 587
            with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
                server.starttls()
                server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
        
        logger.info(f"Email sent successfully to {to_email}")
        return True
        
    except smtplib.SMTPAuthenticationError as e:
        logger.error(f"SMTP Authentication failed: {e}")
        return False
    except smtplib.SMTPRecipientsRefused as e:
        logger.error(f"Recipient email refused: {e}")
        return False
    except smtplib.SMTPServerDisconnected as e:
        logger.error(f"SMTP Server disconnected: {e}")
        return False
    except Exception as e:
        logger.error(f"Error sending email: {e}")
        return False

@app.route('/send_report/<report_id>', methods=['POST'])
def send_report(report_id):
    try:
        logger.info(f"Email send request received for report_id: {report_id}")
        data = request.json or {}
        email = data.get('email')
        logger.info(f"Email address: {email}")
        
        if not email:
            logger.error("No email address provided")
            return jsonify({'status': 'error', 'message': 'Email is required'}), 400
        
        # Check email configuration first
        if not is_email_configured():
            logger.error("Email configuration is incomplete")
            return jsonify({'status': 'error', 'message': 'Email service is not configured. Please contact administrator.'}), 500
        
        logger.info("Email configuration is valid, attempting to send email")
        success = send_report_email(email, report_id)
        if success:
            logger.info(f"Email sent successfully to {email}")
            return jsonify({'status': 'success', 'message': 'Report sent successfully to your email'})
        else:
            logger.error(f"Failed to send email to {email}")
            return jsonify({'status': 'error', 'message': 'Failed to send report. Please check your email address and try again.'}), 500
    except Exception as e:
        logger.error(f"Error in send_report: {str(e)}")
        return jsonify({'status': 'error', 'message': 'An error occurred while sending the report'}), 500

@app.route('/test_email_config', methods=['GET'])
def test_email_config():
    """Test endpoint to check email configuration (admin only)"""
    if not session.get('is_admin'):
        return jsonify({'status': 'error', 'message': 'Unauthorized'}), 403
    
    config_status = {
        'SMTP_SERVER': '✓' if SMTP_SERVER else '✗',
        'SMTP_PORT': '✓' if SMTP_PORT else '✗',
        'SMTP_USERNAME': '✓' if SMTP_USERNAME else '✗',
        'SMTP_PASSWORD': '✓' if SMTP_PASSWORD else '✗',
        'EMAIL_FROM': '✓' if EMAIL_FROM else '✗',
        'is_configured': is_email_configured()
    }
    
    return jsonify({'status': 'success', 'config': config_status})

@app.route('/check_email_config', methods=['GET'])
def check_email_config():
    """Public endpoint to check if email is configured"""
    return jsonify({
        'email_configured': is_email_configured(),
        'message': 'Email service is configured' if is_email_configured() else 'Email service is not configured'
    })

@app.route('/test_send_email', methods=['POST'])
def test_send_email():
    """Test endpoint to debug email sending"""
    try:
        logger.info("Test email endpoint called")
        data = request.json or {}
        email = data.get('email', 'test@example.com')
        logger.info(f"Test email to: {email}")
        
        # Test email configuration
        if not is_email_configured():
            logger.error("Email not configured in test")
            return jsonify({'status': 'error', 'message': 'Email not configured'}), 500
        
        # Try to send a simple test email
        try:
            msg = EmailMessage()
            msg['Subject'] = 'Test Email from Disease Diagnosis System'
            msg['From'] = EMAIL_FROM
            msg['To'] = email
            msg.set_content('This is a test email to verify email functionality.')
            
            if SMTP_PORT == 465:
                # Use SSL for port 465
                with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT) as server:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                    server.send_message(msg)
            else:
                # Use TLS for port 587
                with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
                    server.starttls()
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                    server.send_message(msg)
            
            logger.info(f"Test email sent successfully to {email}")
            return jsonify({'status': 'success', 'message': 'Test email sent successfully'})
            
        except Exception as e:
            logger.error(f"Test email failed: {e}")
            return jsonify({'status': 'error', 'message': f'Email sending failed: {str(e)}'}), 500
            
    except Exception as e:
        logger.error(f"Test endpoint error: {e}")
        return jsonify({'status': 'error', 'message': f'Test failed: {str(e)}'}), 500

if __name__ == "__main__":
    create_admin()  # Ensure admin user is created on startup
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
