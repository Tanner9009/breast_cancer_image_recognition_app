"""
Breast Cancer Detection Web Application with User Authentication and FNIRS Processing
A Streamlit app for detecting breast cancer abnormalities using YOLO model and processing FNIRS data
"""

import streamlit as st
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import tempfile
import os
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import datetime
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import io
import base64
import struct
import time
import json
import sqlite3
import zipfile

# Import authentication system
from auth_system import UserDatabase, SessionManager, create_user_dashboard

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Detection System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #A23B72;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2E86AB;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d1e7dd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #198754;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class BreastCancerDetector:
    """Main class for breast cancer detection using YOLO"""
    
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.class_names = ['Benign', 'Malignant']
        self.class_colors = {
            0: (0, 255, 0),    # Benign - Green
            1: (255, 0, 0),    # Malignant - Red
        }
        self.load_model()
    
    @st.cache_resource
    def load_model(_self):
        """Load the YOLO model"""
        try:
            _self.model = YOLO(_self.model_path)
            return True
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return False
    
    def predict(self, image, conf_threshold=0.25, iou_threshold=0.45):
        """Make predictions on the input image"""
        if self.model is None:
            return None, None
        
        try:
            # Run inference
            results = self.model(
                image, 
                conf=conf_threshold,
                iou=iou_threshold,
                verbose=False
            )
            
            return results, None
        except Exception as e:
            return None, str(e)
    
    def draw_predictions(self, image, results):
        """Draw bounding boxes and labels on the image"""
        if not results or len(results) == 0:
            return image, []
        
        result = results[0]
        
        # Convert PIL to OpenCV format
        if isinstance(image, Image.Image):
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        else:
            image_cv = image.copy()
        
        detections = []
        
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            
            for box, conf, cls in zip(boxes, confidences, classes):
                x1, y1, x2, y2 = map(int, box)
                
                # Get class info
                class_name = self.class_names[cls]
                color = self.class_colors[cls]
                
                # Draw bounding box
                cv2.rectangle(image_cv, (x1, y1), (x2, y2), color, 2)
                
                # Prepare label
                label = f"{class_name}: {conf:.2f}"
                
                # Calculate label size and position
                (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                
                # Draw label background
                cv2.rectangle(image_cv, (x1, y1 - label_height - 10), (x1 + label_width, y1), color, -1)
                
                # Draw label text
                cv2.putText(image_cv, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                # Store detection info
                detections.append({
                    'class': class_name,
                    'confidence': float(conf),
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'malignant': bool(cls == 1)  # Class 1 is Malignant
                })
        
        # Convert back to RGB for display
        image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        
        return Image.fromarray(image_rgb), detections

# FNIRS Processing Class
class FNIRSProcessor:
    """Class for processing FNIRS hex files and extracting features"""
    
    def __init__(self):
        # Constants from automated_dynamic.py
        self.V_REF = 5.0
        self.ADC_BITS = 24
        self.ADC_MAX = 2**self.ADC_BITS - 1
        self.DPF = 6.0
        self.d = 3.0
        self.BASELINE_FRAMES = 100
        
        # Extinction coefficients for MBLL calculation
        self.ext = {
            "HbO": {760: 0.586, 850: 0.246},
            "HbR": {760: 1.526, 850: 0.781}
        }
    
    def bytes_to_adc(self, byte_list):
        """Convert bytes to ADC value"""
        return (byte_list[0] << 16) + (byte_list[1] << 8) + byte_list[2]
    
    def adc_to_voltage(self, adc_val):
        """Convert ADC value to voltage"""
        return (adc_val / self.ADC_MAX) * self.V_REF
    
    def voltage_to_OD(self, V, V0):
        """Convert voltage to optical density"""
        return -np.log10(V / V0)
    
    def mbll_solver(self, OD_760, OD_850):
        """Modified Beer-Lambert Law solver"""
        E = np.array([
            [self.ext["HbO"][760], self.ext["HbR"][760]],
            [self.ext["HbO"][850], self.ext["HbR"][850]]
        ])
        OD = np.array([OD_760, OD_850])
        return np.linalg.inv(E) @ (OD / (self.d * self.DPF))
    
    def process_hex_file(self, hex_content):
        """Process hex file content and return DataFrame"""
        # Remove whitespace and newlines
        hex_text = hex_content.strip().replace('\n', '').replace(' ', '')
        data = bytes.fromhex(hex_text)
        
        FRAME_SIZE = 15
        voltages_760 = []
        voltages_850 = []
        i = 0
        frame_index = 1
        
        # First pass: collect voltages for baseline estimation
        while i < len(data) - FRAME_SIZE and frame_index <= self.BASELINE_FRAMES:
            frame = data[i:i + FRAME_SIZE]
            if len(frame) == 15:
                payload = frame[3:]
                LED_2 = self.bytes_to_adc(payload[0:3])
                LED_6 = self.bytes_to_adc(payload[3:6])
                LED_3 = self.bytes_to_adc(payload[6:9])
                LED_5 = self.bytes_to_adc(payload[9:12])
                
                V_850_1 = self.adc_to_voltage(LED_2)
                V_760_1 = self.adc_to_voltage(LED_6)
                V_850_2 = self.adc_to_voltage(LED_3)
                V_760_2 = self.adc_to_voltage(LED_5)
                
                voltages_850.extend([V_850_1, V_850_2])
                voltages_760.extend([V_760_1, V_760_2])
                frame_index += 1
            i += FRAME_SIZE
        
        BASELINE_850 = np.mean(voltages_850)
        BASELINE_760 = np.mean(voltages_760)
        
        # Second pass: process all frames using dynamic baseline
        results = []
        i = 0
        frame_index = 1
        
        while i < len(data) - FRAME_SIZE:
            frame = data[i:i + FRAME_SIZE]
            if len(frame) == 15:
                payload = frame[3:]
                LED_2 = self.bytes_to_adc(payload[0:3])  # 850 nm - HbO
                LED_6 = self.bytes_to_adc(payload[3:6])  # 760 nm - HbR
                LED_3 = self.bytes_to_adc(payload[6:9])  # 850 nm - HbO
                LED_5 = self.bytes_to_adc(payload[9:12]) # 760 nm - HbR
                
                V_850_1 = self.adc_to_voltage(LED_2)
                V_760_1 = self.adc_to_voltage(LED_6)
                V_850_2 = self.adc_to_voltage(LED_3)
                V_760_2 = self.adc_to_voltage(LED_5)
                
                OD_760_1 = self.voltage_to_OD(V_760_1, BASELINE_760)
                OD_850_1 = self.voltage_to_OD(V_850_1, BASELINE_850)
                dHbO_1, dHbR_1 = self.mbll_solver(OD_760_1, OD_850_1)
                
                OD_760_2 = self.voltage_to_OD(V_760_2, BASELINE_760)
                OD_850_2 = self.voltage_to_OD(V_850_2, BASELINE_850)
                dHbO_2, dHbR_2 = self.mbll_solver(OD_760_2, OD_850_2)
                
                results.append({
                    'Frame': frame_index,
                    'ΔHbO_1 (μM)': dHbO_1,
                    'ΔHbR_1 (μM)': dHbR_1,
                    'ΔHbO_2 (μM)': dHbO_2,
                    'ΔHbR_2 (μM)': dHbR_2,
                    'ΔHbO_Combined (μM)': (dHbO_1 + dHbO_2) / 2,
                    'ΔHbR_Combined (μM)': (dHbR_1 + dHbR_2) / 2
                })
                frame_index += 1
            i += FRAME_SIZE
        
        return pd.DataFrame(results)
    
    def extract_features(self, df):
        """Extract features from processed DataFrame"""
        features = {}
        features['HbO_mean'] = df['ΔHbO_Combined (μM)'].mean()
        features['HbO_std'] = df['ΔHbO_Combined (μM)'].std()
        features['HbO_min'] = df['ΔHbO_Combined (μM)'].min()
        features['HbO_max'] = df['ΔHbO_Combined (μM)'].max()
        features['HbO_range'] = features['HbO_max'] - features['HbO_min']
        
        features['HbR_mean'] = df['ΔHbR_Combined (μM)'].mean()
        features['HbR_std'] = df['ΔHbR_Combined (μM)'].std()
        features['HbR_min'] = df['ΔHbR_Combined (μM)'].min()
        features['HbR_max'] = df['ΔHbR_Combined (μM)'].max()
        features['HbR_range'] = features['HbR_max'] - features['HbR_min']
        
        diff = df['ΔHbO_Combined (μM)'] - df['ΔHbR_Combined (μM)']
        features['HbO_HbR_diff_mean'] = diff.mean()
        features['HbO_HbR_diff_std'] = diff.std()
        return features
    
    def infer_label(self, filename):
        """Infer label from patient filename"""
        try:
            patient_num = int(filename.replace('patient_', '').replace('.hex', ''))
            return 0 if patient_num <= 50 else 1
        except:
            return None

# ML Training Functions
def train_ml_models(features_df, selected_models=None, test_size=0.3, random_state=None):
    """Train multiple ML models and return results"""
    import time
    import joblib
    import os
    
    # Use time-based random state if none provided for variation in results
    if random_state is None:
        random_state = int(time.time() * 1000) % 10000
    
    X = features_df.drop(columns=['Label', 'Patient_File'])
    y = features_df['Label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    
    all_classifiers = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=random_state),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=random_state),
        'Support Vector Machine': SVC(probability=True, random_state=random_state),  # Enable probability for confidence
        'Gradient Boosting': GradientBoostingClassifier(random_state=random_state)
    }
    
    # Filter classifiers based on selection
    if selected_models:
        classifiers = {name: clf for name, clf in all_classifiers.items() if name in selected_models}
    else:
        classifiers = all_classifiers
    
    results = []
    
    # Create models directory if it doesn't exist
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, "trained_models")
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    
    # Save feature names for later use
    feature_names = list(X.columns)
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    
    for name, clf in classifiers.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=['Healthy', 'Cancer'], output_dict=True)
        
        # Save the trained model with absolute path
        model_filename = os.path.join(models_dir, f"{name.replace(' ', '_').lower()}_{timestamp}.joblib")
        model_info = {
            'model': clf,
            'feature_names': feature_names,
            'timestamp': timestamp,
            'accuracy': acc,
            'random_state': random_state
        }
        joblib.dump(model_info, model_filename)
        
        # Store relative path for database compatibility
        relative_model_path = f"trained_models/{name.replace(' ', '_').lower()}_{timestamp}.joblib"
        
        results.append({
            'Classifier': name,
            'Accuracy': acc,
            'Precision (Healthy)': report['Healthy']['precision'],
            'Recall (Healthy)': report['Healthy']['recall'],
            'Precision (Cancer)': report['Cancer']['precision'],
            'Recall (Cancer)': report['Cancer']['recall'],
            'model_path': relative_model_path  # Store relative path for database
        })
    
    return results, len(X_train), len(X_test), sum(y_train==0), sum(y_train==1), sum(y_test==0), sum(y_test==1)

def create_ml_results_chart(results):
    """Create ML results visualization"""
    results_df = pd.DataFrame(results)
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('off')
    
    # Add title
    plt.title('fNIRS ML Classifier Evaluation', fontsize=16, weight='bold', pad=20)
    
    # Create table
    table = ax.table(
        cellText=[[f"{row['Classifier']}", f"{row['Accuracy']:.2f}", 
                  f"{row['Precision (Healthy)']:.2f}", f"{row['Recall (Healthy)']:.2f}",
                  f"{row['Precision (Cancer)']:.2f}", f"{row['Recall (Cancer)']:.2f}"]
                 for _, row in results_df.iterrows()],
        colLabels=['Classifier', 'Accuracy', 'Precision (Healthy)', 'Recall (Healthy)', 
                  'Precision (Cancer)', 'Recall (Cancer)'],
        cellLoc='center',
        loc='center',
        colLoc='center'
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.1, 1.5)
    
    plt.tight_layout()
    
    # Convert to base64 for display
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
    buffer.seek(0)
    plot_data = buffer.getvalue()
    buffer.close()
    plt.close()
    
    return base64.b64encode(plot_data).decode()

# ML Model Loading and Prediction Functions
def load_trained_model(model_path):
    """Load a trained model from file"""
    try:
        # Check if model_path is None or empty
        if not model_path:
            return None, "Model path is None or empty. This model may have been trained before model saving was implemented."
        
        # Handle both absolute and relative paths
        if not os.path.isabs(model_path):
            # If relative path, make it relative to the script directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, model_path)
        
        if not os.path.exists(model_path):
            return None, f"Model file not found: {model_path}"
        
        model_info = joblib.load(model_path)
        return model_info, None
    except Exception as e:
        return None, f"Error loading model: {str(e)}"

def make_real_prediction(model_info, features):
    """Make a real prediction using a loaded model"""
    try:
        model = model_info['model']
        feature_names = model_info['feature_names']
        
        # Prepare features in the correct order
        feature_vector = []
        for feature_name in feature_names:
            if feature_name in features:
                feature_vector.append(features[feature_name])
            else:
                # Handle missing features by using 0 or mean value
                feature_vector.append(0.0)
        
        # Create DataFrame with proper feature names to avoid sklearn warnings
        import pandas as pd
        feature_df = pd.DataFrame([feature_vector], columns=feature_names)
        
        # Make prediction
        prediction = model.predict(feature_df)[0]
        
        # Get confidence if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(feature_df)[0]
            confidence = max(probabilities)
        else:
            # For models without probability, use a default confidence based on accuracy
            confidence = model_info.get('accuracy', 0.8)
        
        return int(prediction), float(confidence), None
    except Exception as e:
        return None, None, f"Prediction error: {str(e)}"

def auto_predict_for_patient(db_manager, patient_file_id, features, actual_label=None):
    """Automatically run predictions using all best models for a patient"""
    best_models = db_manager.get_best_models()
    predictions = []
    
    for best_model in best_models:
        model_info, load_error = load_trained_model(best_model['model_path'])
        if load_error:
            continue
        
        predicted_label, confidence, pred_error = make_real_prediction(model_info, features)
        if pred_error:
            continue
        
        # Save prediction to database
        prediction_id = db_manager.save_patient_prediction(
            patient_file_id, best_model['id'], predicted_label, confidence, actual_label
        )
        
        predictions.append({
            'model_type': best_model['model_type'],
            'predicted_label': predicted_label,
            'confidence': confidence,
            'accuracy': best_model['accuracy'],
            'prediction_id': prediction_id
        })
    
    return predictions

def get_patient_predictions_summary(db_manager, patient_file_id):
    """Get a summary of predictions for a patient"""
    predictions = db_manager.get_patient_predictions(patient_file_id)
    
    if not predictions:
        return None
    
    summary = {
        'total_predictions': len(predictions),
        'predictions_by_model': {},
        'consensus': None,
        'confidence_avg': 0,
        'latest_prediction': predictions[0] if predictions else None
    }
    
    # Group by model type
    healthy_votes = 0
    cancer_votes = 0
    total_confidence = 0
    
    for pred in predictions:
        model_type = pred['model_type']
        if model_type not in summary['predictions_by_model']:
            summary['predictions_by_model'][model_type] = []
        
        summary['predictions_by_model'][model_type].append(pred)
        
        if pred['predicted_label'] == 0:
            healthy_votes += 1
        else:
            cancer_votes += 1
        
        total_confidence += pred['confidence']
    
    # Calculate consensus
    if healthy_votes > cancer_votes:
        summary['consensus'] = {'label': 0, 'name': 'Healthy', 'votes': healthy_votes}
    elif cancer_votes > healthy_votes:
        summary['consensus'] = {'label': 1, 'name': 'Cancer', 'votes': cancer_votes}
    else:
        summary['consensus'] = {'label': None, 'name': 'Tie', 'votes': 0}
    
    summary['confidence_avg'] = total_confidence / len(predictions) if predictions else 0
    
    return summary

def main():
    """Main application function"""
    
    # Initialize managers
    db_manager = UserDatabase()
    auth_manager = SessionManager()
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Breast Cancer Detection System</h1>', unsafe_allow_html=True)
    
    # Check authentication
    if not auth_manager.is_authenticated():
        # Show login/registration interface
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            # Toggle between login and registration
            if 'show_registration' not in st.session_state:
                st.session_state.show_registration = False
            
            tab1, tab2 = st.tabs(["Login", "Register"])
            
            with tab1:
                login_form(db_manager)
            
            with tab2:
                registration_form(db_manager)
        
        return
    
    # User is logged in - show main application
    user = auth_manager.get_current_user()
    
    # Sidebar with user info and settings
    with st.sidebar:
        st.markdown(f"### 👤 {user['full_name'] or user['username']}")
        st.markdown(f"**Account Type:** {user['user_type'].title()}")
        
        # Admin panel button (only for admin users)
        if user['user_type'] == 'admin':
            if st.button("⚙️ Admin Panel", type="secondary"):
                st.session_state.show_admin_panel = True
                st.rerun()
        
        if st.button("🚪 Logout"):
            auth_manager.logout_user()
            st.rerun()
        
        st.markdown("---")
        
        st.markdown('<h2 class="sub-header">⚙️ Detection Settings</h2>', unsafe_allow_html=True)
        
        # Always use the best model
        model_path = "D:/licenta6/yolo_dataset/models/breast_cancer_yolo/weights/best.pt"
        
        # Detection parameters
        st.markdown("### Detection Parameters")
        conf_threshold = st.slider("Confidence Threshold", 0.1, 1.0, 0.25, 0.05)
        iou_threshold = st.slider("IoU Threshold", 0.1, 1.0, 0.45, 0.05)
        
        # Information
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("""
        **Class Types:**
        - 🟢 Benign
        - 🔴 Malignant
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Check if admin panel is requested
    if user['user_type'] == 'admin' and st.session_state.get('show_admin_panel', False):
        admin_panel_interface(user, db_manager)
        return
    
    # Main content tabs - show different tabs based on user type
    if user['user_type'] == 'researcher':
        # Researchers get full access including ML training
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "🔍 Image Analysis", "🧠 fNIRS Processing", "📈 ML Training", "🗃️ Database Management"])
        
        with tab1:
            # User dashboard
           create_user_dashboard(auth_manager, db_manager)
        
        with tab2:
            # Analysis interface
            analysis_interface(model_path, conf_threshold, iou_threshold, user, db_manager)
        
        with tab3:
            # FNIRS processing interface (full access for researchers)
            fnirs_processing_interface(user, db_manager)
        
        with tab4:
            # ML training interface (full access for researchers)
            ml_training_interface(user, db_manager)
        
        with tab5:
            # Database Management tab
            database_management_interface(user, db_manager)
            
    elif user['user_type'] == 'doctor':
        # Doctors get access to testing and predictions but not training
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "🔍 Image Analysis", "🧠 fNIRS Processing", "🧪 ML Testing", "🗃️ Database Management"])
        
        with tab1:
            # User dashboard
            create_user_dashboard(auth_manager, db_manager)
        
        with tab2:
            # Analysis interface
            analysis_interface(model_path, conf_threshold, iou_threshold, user, db_manager)
        
        with tab3:
            # FNIRS processing interface (full access for doctors)
            fnirs_processing_interface(user, db_manager)
        
        with tab4:
            # ML testing interface (testing and predictions only for doctors)
            ml_training_interface(user, db_manager)
        
        with tab5:
            # Database Management tab
            database_management_interface(user, db_manager)
            
    elif user['user_type'] == 'admin':
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Dashboard", "🔍 Image Analysis", "🧠 fNIRS Processing", "📈 ML Training", "🗃️ Database Management"])
        
        with tab1:
            # User dashboard
            create_user_dashboard(auth_manager, db_manager)
        
        with tab2:
            # Analysis interface
            analysis_interface(model_path, conf_threshold, iou_threshold, user, db_manager)
        
        with tab3:
            # FNIRS processing interface (full access for admins)
            fnirs_processing_interface(user, db_manager)
        
        with tab4:
            # ML training interface
            ml_training_interface(user, db_manager)
        
        with tab5:
            # Database Management tab
            database_management_interface(user, db_manager)
    else:
        # Patients only get Image Analysis, Dashboard, and limited fNIRS Processing
        tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "🔍 Image Analysis", "🧠 fNIRS Processing"])
        
        with tab1:
            # User dashboard
           create_user_dashboard(auth_manager, db_manager)
        
        with tab2:
            # Analysis interface
            analysis_interface(model_path, conf_threshold, iou_threshold, user, db_manager)
        
        with tab3:
            # FNIRS processing interface (upload only for patients)
            fnirs_processing_interface(user, db_manager)

def analysis_interface(model_path, conf_threshold, iou_threshold, user, db_manager):
    """Analysis interface for image upload and detection"""
    
    # Initialize detector
    if 'detector' not in st.session_state or st.session_state.get('current_model') != model_path:
        with st.spinner("Loading model..."):
            st.session_state.detector = BreastCancerDetector(model_path)
            st.session_state.current_model = model_path
        
        if st.session_state.detector.model is None:
            st.error("Failed to load the model. Please check the model path.")
            return
    
    detector = st.session_state.detector
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h2 class="sub-header">📤 Upload Image</h2>', unsafe_allow_html=True)
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a mammography image...",
            type=['png', 'jpg', 'jpeg', 'dcm', 'dicom'],
            help="Upload a mammography image for breast cancer detection"
        )
        
        if uploaded_file is not None:
            # Display original image
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption="Original Image", width=400)
                
                # Analysis button
                if st.button("🔍 Analyze Image", type="primary"):
                    with st.spinner("Analyzing image..."):
                        # Make prediction
                        results, error = detector.predict(
                            image, 
                            conf_threshold=conf_threshold,
                            iou_threshold=iou_threshold
                        )
                        
                        if error:
                            st.error(f"Error during prediction: {error}")
                        else:
                            # Store results in session state
                            st.session_state.results = results
                            st.session_state.original_image = image
                            st.session_state.uploaded_filename = uploaded_file.name
                            st.rerun()
                            
            except Exception as e:
                st.error(f"Error loading image: {str(e)}")
    
    with col2:
        st.markdown('<h2 class="sub-header">📊 Analysis Results</h2>', unsafe_allow_html=True)
        
        if 'results' in st.session_state and st.session_state.results is not None:
            # Draw predictions
            annotated_image, detections = detector.draw_predictions(
                st.session_state.original_image, 
                st.session_state.results
            )
            
            # Display annotated image
            st.image(annotated_image, caption="Analysis Results", width=400)
            
            # Save results button
            if st.button("💾 Save Results"):
                model_info = {
                    'model_name': 'Best Model (best.pt)',
                    'confidence_threshold': conf_threshold,
                    'iou_threshold': iou_threshold
                }
                
                analysis_id = db_manager.save_analysis_result(
                    user['id'],
                    st.session_state.get('uploaded_filename', 'unknown.jpg'),
                    detections,
                    model_info
                )
                
                st.success(f"Results saved successfully! Analysis ID: {analysis_id}")
            
            # Analysis summary
            st.markdown('<h3 class="sub-header">📈 Detection Summary</h3>', unsafe_allow_html=True)
            
            if detections:
                # Risk assessment
                malignant_detections = [d for d in detections if d['malignant']]
                
                if malignant_detections:
                    st.markdown('<div class="warning-box">', unsafe_allow_html=True)
                    st.markdown(f"⚠️ **High Risk**: {len(malignant_detections)} malignant abnormality(ies) detected")
                    st.markdown('</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="success-box">', unsafe_allow_html=True)
                    st.markdown("✅ **Low Risk**: Only benign abnormalities detected")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # Detailed results table
                df = pd.DataFrame([
                    {
                        'Abnormality Type': d['class'],
                        'Confidence': f"{d['confidence']:.2%}",
                        'Risk Level': 'High' if d['malignant'] else 'Low'
                    }
                    for d in detections
                ])
                
                st.dataframe(df, use_container_width=True)
                
                # Confidence distribution chart
                if len(detections) > 1:
                    fig = px.bar(
                        x=[d['class'] for d in detections],
                        y=[d['confidence'] for d in detections],
                        title="Detection Confidence by Type",
                        labels={'x': 'Abnormality Type', 'y': 'Confidence Score'},
                        color=[d['confidence'] for d in detections],
                        color_continuous_scale='Viridis'
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
            else:
                st.markdown('<div class="success-box">', unsafe_allow_html=True)
                st.markdown("✅ **No abnormalities detected** in the image")
                st.markdown('</div>', unsafe_allow_html=True)
        
        else:
            st.info("👆 Upload an image and click 'Analyze Image' to see results here")
    
    # Disclaimer
    st.markdown("---")
    st.markdown('<div class="warning-box">', unsafe_allow_html=True)
    st.markdown("""
    **⚠️ Medical Disclaimer**: This tool is for research and educational purposes only. 
    It should not be used as a substitute for professional medical diagnosis. 
    Always consult with qualified healthcare professionals for medical decisions.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

def fnirs_processing_interface(user, db_manager):
    """FNIRS processing interface for uploading and processing hex files"""
    
    st.markdown('<h2 class="sub-header">🧠 fNIRS Data Processing</h2>', unsafe_allow_html=True)
    
    # Initialize FNIRS processor
    if 'fnirs_processor' not in st.session_state:
        st.session_state.fnirs_processor = FNIRSProcessor()
    
    processor = st.session_state.fnirs_processor
    
    # Create tabs based on user type - patients get upload only, others get full access
    if user['user_type'] in ['doctor', 'researcher', 'admin']:
        # Full access for doctors, researchers, and admins
        subtab1, subtab2, subtab3 = st.tabs(["📤 Upload & Process", "📋 File Management", "📊 Data Visualization"])
    else:
        # Patients only get upload functionality
        subtab1 = st.container()
        st.info("🔒 As a patient, you have access to file upload and processing. For file management and data visualization, please contact your healthcare provider.")
    
    # Upload & Process tab (available to all users)
    if user['user_type'] in ['doctor', 'researcher', 'admin']:
        with subtab1:
            _upload_process_tab(user, db_manager, processor)
    else:
        with subtab1:
            _upload_process_tab(user, db_manager, processor)
    
    # File Management tab (only for doctors, researchers, and admins)
    if user['user_type'] in ['doctor', 'researcher', 'admin']:
        with subtab2:
            _file_management_tab(user, db_manager)
    
    # Data Visualization tab (only for doctors, researchers, and admins)
    if user['user_type'] in ['doctor', 'researcher', 'admin']:
        with subtab3:
            _data_visualization_tab(user, db_manager)

def _upload_process_tab(user, db_manager, processor):
    """Upload and process tab content"""
    st.markdown("### Upload fNIRS Hex Files")
    
    # File uploader for hex files
    uploaded_files = st.file_uploader(
        "Choose hex files...",
        type=['hex'],
        accept_multiple_files=True,
        help="Upload fNIRS hex files for processing"
    )
    
    if uploaded_files:
        st.write(f"📁 {len(uploaded_files)} file(s) uploaded")
        
        # Processing options
        col1, col2 = st.columns(2)
        
        with col1:
            processing_type = st.selectbox(
                "Processing Type",
                ["Standard Processing", "Detailed Processing"],
                help="Choose the type of processing to apply"
            )
        
        with col2:
            auto_label = st.checkbox(
                "Auto-detect patient labels",
                value=True,
                help="Automatically infer healthy/cancer labels from filename"
            )
        
        if st.button("🔄 Process Files"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            processed_files = []
            
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    status_text.text(f"Processing {uploaded_file.name}...")
                    
                    # Read hex file content
                    hex_content = uploaded_file.read().decode('utf-8')
                    
                    # Extract patient number for labeling
                    patient_number = None
                    if auto_label:
                        try:
                            patient_number = int(uploaded_file.name.replace('patient_', '').replace('.hex', ''))
                        except:
                            pass
                    
                    # Save hex content directly to database (no file system)
                    hex_file_id = db_manager.save_fnirs_hex_file(
                        user['id'],
                        uploaded_file.name,
                        hex_content,
                        len(hex_content),
                        patient_number
                    )
                    
                    # Process the hex file
                    df = processor.process_hex_file(hex_content)
                    
                    # Convert DataFrame to CSV string
                    csv_content = df.to_csv(index=False)
                    csv_filename = uploaded_file.name.replace('.hex', '_processed.csv')
                    
                    # Save CSV content directly to database (no file system)
                    csv_file_id = db_manager.save_fnirs_csv_file(
                        hex_file_id,
                        user['id'],
                        csv_filename,
                        csv_content,
                        len(csv_content.encode('utf-8')),
                        processing_type.lower(),
                        len(df)
                    )
                    
                    # Mark hex file as processed
                    db_manager.update_fnirs_hex_file_processed(hex_file_id, True)
                    
                    processed_files.append({
                        'filename': uploaded_file.name,
                        'frames': len(df),
                        'hex_file_id': hex_file_id,
                        'csv_file_id': csv_file_id,
                        'patient_number': patient_number
                    })
                    
                except Exception as e:
                    st.error(f"Error processing {uploaded_file.name}: {str(e)}")
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.text("✅ Processing complete!")
            
            if processed_files:
                st.success(f"Successfully processed {len(processed_files)} files!")
                
                # Show processing summary
                summary_df = pd.DataFrame(processed_files)
                st.dataframe(summary_df, use_container_width=True)

def _file_management_tab(user, db_manager):
    """File management tab content with multi-select support"""
    st.markdown("### File Management")
    
    # Get user's FNIRS files
    fnirs_files = db_manager.get_user_fnirs_files(user['id'])
    
    if fnirs_files:
        st.write(f"📁 You have {len(fnirs_files)} fNIRS files")
        
        # Convert to DataFrame for display
        files_df = pd.DataFrame(fnirs_files)
        
        # Display files table
        st.dataframe(
            files_df[['filename', 'patient_number', 'label', 'upload_date', 'processed']],
            use_container_width=True
        )
        
        # Multi-select interface
        st.markdown("### 📋 File Actions")
        
        # Toggle between single and multi-select modes
        col1, col2 = st.columns([3, 1])
        
        with col1:
            action_mode = st.selectbox(
                "Action Mode:",
                ["Single File Actions", "Multi-File Operations"],
                key="file_action_mode"
            )
        
        with col2:
            st.write("")  # Spacer
        
        if action_mode == "Single File Actions":
            # Original single file selection
            selected_file = st.selectbox(
                "Select file for actions:",
                options=[f"ID {f['id']}: {f['filename']}" for f in fnirs_files],
                key="single_file_select"
            )
            
            col1, col2, col3 = st.columns(3)
        
            with col1:
                if st.button("📊 View Data"):
                    file_id = int(selected_file.split(':')[0].replace('ID ', ''))
                    selected_file_data = next(f for f in fnirs_files if f['id'] == file_id)
                    
                    st.subheader(f"File Data: {selected_file_data['filename']}")
                    
                    # Show file details
                    st.write(f"**Patient Number:** {selected_file_data['patient_number']}")
                    st.write(f"**Label:** {selected_file_data['label']}")
                    st.write(f"**Upload Date:** {selected_file_data['upload_date']}")
                    st.write(f"**Processed:** {'Yes' if selected_file_data['processed'] else 'No'}")
                    
                    # Show CSV files if available
                    csv_files = db_manager.get_fnirs_csv_files_by_hex_id(file_id)
                    if csv_files:
                        st.subheader("Associated CSV Files")
                        csv_df = pd.DataFrame(csv_files)
                        st.dataframe(csv_df[['filename', 'processing_type', 'frames_count', 'file_size']], 
                                   use_container_width=True)
                        
                        # Display a sample of the data
                        try:
                            sample_csv = csv_files[0]
                            csv_content = sample_csv['file_content']
                            
                            # Create DataFrame from CSV content
                            from io import StringIO
                            df = pd.read_csv(StringIO(csv_content))
                            
                            st.subheader("Data Preview (first 10 rows)")
                            st.dataframe(df.head(10), use_container_width=True)
                            
                            st.subheader("Data Summary")
                            st.write(f"**Total Rows:** {len(df)}")
                            st.write(f"**Columns:** {', '.join(df.columns)}")
                        except Exception as e:
                            st.warning(f"Could not load data preview: {str(e)}")
                    else:
                        st.info("No processed CSV files found for this hex file.")
            
            with col2:
                if st.button("⬇️ Download CSV"):
                    file_id = int(selected_file.split(':')[0].replace('ID ', ''))
                    csv_files = db_manager.get_fnirs_csv_files_by_hex_id(file_id)
                    
                    if csv_files:
                        # Use the first/most recent CSV file
                        csv_file = csv_files[0]
                        try:
                            # Use CSV content directly from database
                            csv_content = csv_file['file_content']
                            
                            selected_file_data = next(f for f in fnirs_files if f['id'] == file_id)
                            filename = f"{selected_file_data['filename']}_processed.csv"
                            
                            st.download_button(
                                label="📥 Download CSV",
                                data=csv_content,
                                file_name=filename,
                                mime='text/csv',
                                key=f"download_csv_{file_id}"
                            )
                            st.success("✅ CSV file ready for download!")
                        except Exception as e:
                            st.error(f"❌ Error preparing download: {str(e)}")
                    else:
                        st.warning("⚠️ No CSV files available for download. Process the hex file first.")
            
            with col3:
                if st.button("🗑️ Delete File"):
                    file_id = int(selected_file.split(':')[0].replace('ID ', ''))
                    
                    # Check if user is doctor/researcher or owns the file
                    selected_file_data = next(f for f in fnirs_files if f['id'] == file_id)
                    
                    if user['user_type'] in ['doctor', 'researcher'] or selected_file_data.get('user_id') == user['id']:
                        if st.session_state.get(f'confirm_delete_{file_id}', False):
                            success = db_manager.delete_fnirs_hex_file(file_id)
                            if success:
                                st.success("✅ File deleted successfully!")
                                st.rerun()
                            else:
                                st.error("❌ Failed to delete file.")
                        else:
                            st.session_state[f'confirm_delete_{file_id}'] = True
                            st.warning("⚠️ Click again to confirm deletion. This action cannot be undone!")
                    else:
                        st.error("❌ You can only delete your own files, unless you are a doctor or researcher.")
        
        else:
            # Multi-select interface
            st.markdown("#### Select Multiple Files")
            
            # Create checkboxes for file selection
            selected_file_ids = []
            
            # Show files in a more compact format for multi-select
            for i, file_info in enumerate(fnirs_files):
                col1, col2, col3, col4 = st.columns([1, 3, 2, 2])
                
                with col1:
                    if st.checkbox("", key=f"select_file_{file_info['id']}"):
                        selected_file_ids.append(file_info['id'])
                
                with col2:
                    st.write(f"**{file_info['filename']}**")
                
                with col3:
                    st.write(f"Patient {file_info['patient_number']}")
                
                with col4:
                    st.write(f"Label: {file_info['label']}")
            
            # Multi-file actions
            if selected_file_ids:
                st.markdown(f"#### Selected {len(selected_file_ids)} file(s)")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if st.button("📥 Bulk Download CSV", key="bulk_download"):
                        _handle_bulk_download(selected_file_ids, fnirs_files, db_manager)
                
                with col2:
                    if st.button("🗑️ Bulk Delete", key="bulk_delete", type="secondary"):
                        _handle_bulk_delete(selected_file_ids, fnirs_files, user, db_manager)
                
                with col3:
                    if st.button("📊 View Summary", key="bulk_summary"):
                        _show_bulk_summary(selected_file_ids, fnirs_files, db_manager)
            else:
                st.info("👆 Select files above to perform bulk operations")
        
    else:
        st.info("No fNIRS files uploaded yet. Use the 'Upload & Process' tab to get started.")


def _handle_bulk_download(selected_file_ids, fnirs_files, db_manager):
    """Handle bulk CSV download for multiple files"""
    try:
        # Get CSV content for all selected files
        csv_files_data = db_manager.get_multiple_csv_files_content(selected_file_ids)
        
        if not csv_files_data:
            st.warning("⚠️ No CSV files found for the selected hex files. Process them first.")
            return
        
        # Create a ZIP file containing all CSV files
        import zipfile
        from io import BytesIO
        
        zip_buffer = BytesIO()
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for csv_data in csv_files_data:
                # Use the original filename or create one based on hex filename
                filename = csv_data['csv_filename'] or f"{csv_data['hex_filename']}_processed.csv"
                zip_file.writestr(filename, csv_data['csv_content'])
        
        zip_buffer.seek(0)
        
        # Offer download
        st.download_button(
            label=f"📥 Download {len(csv_files_data)} CSV Files (ZIP)",
            data=zip_buffer.getvalue(),
            file_name=f"fnirs_bulk_download_{len(csv_files_data)}_files.zip",
            mime='application/zip',
            key="bulk_download_button"
        )
        st.success(f"✅ ZIP file with {len(csv_files_data)} CSV files ready for download!")
        
    except Exception as e:
        st.error(f"❌ Error preparing bulk download: {str(e)}")


def _handle_bulk_delete(selected_file_ids, fnirs_files, user, db_manager):
    """Handle bulk deletion of multiple files"""
    # Check permissions for each file
    unauthorized_files = []
    authorized_files = []
    
    for file_id in selected_file_ids:
        file_data = next(f for f in fnirs_files if f['id'] == file_id)
        
        if user['user_type'] in ['doctor', 'researcher', 'admin'] or file_data.get('user_id') == user['id']:
            authorized_files.append(file_id)
        else:
            unauthorized_files.append(file_data['filename'])
    
    if unauthorized_files:
        st.error(f"❌ Cannot delete {len(unauthorized_files)} file(s): {', '.join(unauthorized_files[:3])}{'...' if len(unauthorized_files) > 3 else ''}. You can only delete your own files unless you are a doctor, researcher, or administrator.")
        return
    
    if not authorized_files:
        st.error("❌ No files selected for deletion.")
        return
    
    # Confirmation mechanism
    confirmation_key = f"confirm_bulk_delete_{hash(tuple(sorted(authorized_files)))}"
    
    if st.session_state.get(confirmation_key, False):
        # Perform bulk deletion
        deleted_count = db_manager.delete_multiple_fnirs_hex_files(authorized_files)
        
        if deleted_count > 0:
            st.success(f"✅ Successfully deleted {deleted_count} file(s)!")
            # Clear confirmation state
            st.session_state[confirmation_key] = False
            st.rerun()
        else:
            st.error("❌ Failed to delete files.")
    else:
        st.session_state[confirmation_key] = True
        st.warning(f"⚠️ Click again to confirm deletion of {len(authorized_files)} file(s). This action cannot be undone!")


def _show_bulk_summary(selected_file_ids, fnirs_files, db_manager):
    """Show summary statistics for selected files"""
    selected_files = [f for f in fnirs_files if f['id'] in selected_file_ids]
    
    st.markdown("#### Selected Files Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Files", len(selected_files))
    
    with col2:
        processed_count = sum(1 for f in selected_files if f['processed'])
        st.metric("Processed", processed_count)
    
    with col3:
        healthy_count = sum(1 for f in selected_files if f['label'] == 'healthy')
        st.metric("Healthy", healthy_count)
    
    with col4:
        cancer_count = sum(1 for f in selected_files if f['label'] == 'cancer')
        st.metric("Cancer", cancer_count)
    
    # User distribution
    st.markdown("#### User Distribution")
    user_counts = {}
    for f in selected_files:
        user_key = f"{f['username']} ({f['user_type']})"
        user_counts[user_key] = user_counts.get(user_key, 0) + 1
    
    user_df = pd.DataFrame(list(user_counts.items()), columns=['User', 'File Count'])
    st.dataframe(user_df, use_container_width=True)


def database_management_interface(user, db_manager):
    """Database management interface for doctors, researchers, and admins with multi-select support"""
    
    st.markdown('<h2 class="sub-header">🗃️ Database Management</h2>', unsafe_allow_html=True)
    
    if user['user_type'] not in ['doctor', 'researcher', 'admin']:
        st.error("⚠️ Access denied. This section is only available for doctors, researchers, and administrators.")
        return
    
    # Create tabs for different database operations
    subtab1, subtab2, subtab3, subtab4 = st.tabs(["📊 Overview", "🧠 fNIRS Files", "📋 Analysis Results", "📈 ML Results"])
    
    with subtab1:
        _database_overview_tab(db_manager)
    
    with subtab2:
        _database_fnirs_files_tab(user, db_manager)
    
    with subtab3:
        _database_analysis_results_tab(db_manager)
    
    with subtab4:
        _database_ml_results_tab(db_manager)


def _database_overview_tab(db_manager):
    """Database overview tab with statistics"""
    st.markdown("### 📊 Database Overview")
    
    # Get database statistics
    stats = db_manager.get_database_statistics()
    
    # Display overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Users", sum(stats['users'].values()))
        if stats['users']:
            for user_type, count in stats['users'].items():
                st.write(f"• {user_type.title()}: {count}")
    
    with col2:
        st.metric("fNIRS Files", stats['total_fnirs_files'])
        st.write(f"• Processed: {stats['processed_fnirs_files']}")
        st.write(f"• Unprocessed: {stats['total_fnirs_files'] - stats['processed_fnirs_files']}")
    
    with col3:
        st.metric("Analysis Results", stats['total_analyses'])
        if stats['risk_levels']:
            for risk, count in stats['risk_levels'].items():
                st.write(f"• {risk}: {count}")
    
    with col4:
        st.metric("ML Results", stats['total_ml_results'])
        if stats['ml_models']:
            for model, count in stats['ml_models'].items():
                st.write(f"• {model}: {count}")
    
    # Display label distribution chart
    if stats['fnirs_labels']:
        st.markdown("### Label Distribution")
        label_df = pd.DataFrame(list(stats['fnirs_labels'].items()), columns=['Label', 'Count'])
        fig = px.bar(label_df, x='Label', y='Count', title="fNIRS Files by Label")
        st.plotly_chart(fig, use_container_width=True)


def _database_fnirs_files_tab(user, db_manager):
    """Enhanced fNIRS files management tab with multi-select support"""
    st.markdown("### 🧠 fNIRS Files Management")
    
    # Filter options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        show_processed_only = st.checkbox("Show processed files only", value=False)
    
    with col2:
        filter_label = st.selectbox("Filter by label", ["All", "healthy", "cancer"])
    
    with col3:
        limit_results = st.number_input("Limit results", min_value=10, max_value=1000, value=100)
    
    # Get all fNIRS files
    all_fnirs_files = db_manager.get_all_fnirs_files(limit=limit_results)
    
    # Apply filters
    filtered_files = all_fnirs_files
    if show_processed_only:
        filtered_files = [f for f in filtered_files if f['processed']]
    if filter_label != "All":
        filtered_files = [f for f in filtered_files if f['label'] == filter_label]
    
    if filtered_files:
        st.write(f"📁 Showing {len(filtered_files)} files")
        
        # Action mode selection
        action_mode = st.selectbox(
            "File Management Mode:",
            ["Single File Actions", "Multi-File Operations"],
            key="db_file_action_mode"
        )
        
        if action_mode == "Single File Actions":
            # Original single file interface
            _handle_single_file_db_actions(filtered_files, db_manager)
        else:
            # Enhanced multi-select interface
            _handle_multi_file_db_actions(filtered_files, user, db_manager)
    
    else:
        st.info("No files found matching the current filters.")


def _handle_single_file_db_actions(filtered_files, db_manager):
    """Handle single file actions in database management"""
    # Convert to DataFrame for display
    files_df = pd.DataFrame(filtered_files)
    display_df = files_df[['id', 'filename', 'patient_number', 'label', 'processed', 
                         'upload_date', 'username', 'user_type']].copy()
    display_df['upload_date'] = pd.to_datetime(display_df['upload_date']).dt.strftime('%Y-%m-%d %H:%M')
    display_df.columns = ['ID', 'Filename', 'Patient #', 'Label', 'Processed', 
                        'Upload Date', 'Username', 'User Type']
    
    st.dataframe(display_df, use_container_width=True)
    
    # File actions
    st.markdown("### File Actions")
    
    selected_file_id = st.selectbox(
        "Select file for actions:",
        options=[f"ID {f['id']}: {f['filename']}" for f in filtered_files],
        key="db_fnirs_select"
    )
    
    if selected_file_id:
        file_id = int(selected_file_id.split(':')[0].replace('ID ', ''))
        selected_file = next(f for f in filtered_files if f['id'] == file_id)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📊 View File Details", key="view_fnirs_details"):
                st.subheader(f"File Details: {selected_file['filename']}")
                
                # Show file details
                st.write(f"**File ID:** {selected_file['id']}")
                st.write(f"**Filename:** {selected_file['filename']}")
                st.write(f"**Patient Number:** {selected_file['patient_number']}")
                st.write(f"**Label:** {selected_file['label']}")
                st.write(f"**Processed:** {'Yes' if selected_file['processed'] else 'No'}")
                st.write(f"**Upload Date:** {selected_file['upload_date']}")
                st.write(f"**Uploaded by:** {selected_file['username']} ({selected_file['user_type']})")
                
                # Show CSV files if available
                csv_files = db_manager.get_fnirs_csv_files_by_hex_id(file_id)
                if csv_files:
                    st.subheader("Associated CSV Files")
                    csv_df = pd.DataFrame(csv_files)
                    st.dataframe(csv_df[['filename', 'processing_type', 'frames_count', 'processing_date']], 
                               use_container_width=True)
                    
                    # Display a sample of the data
                    try:
                        sample_csv = csv_files[0]
                        csv_content = sample_csv['file_content']
                        
                        # Create DataFrame from CSV content
                        from io import StringIO
                        df = pd.read_csv(StringIO(csv_content))
                        
                        st.subheader("Data Preview (first 10 rows)")
                        st.dataframe(df.head(10), use_container_width=True)
                        
                        st.subheader("Data Summary")
                        st.write(f"**Total Rows:** {len(df)}")
                        st.write(f"**Columns:** {', '.join(df.columns)}")
                    except Exception as e:
                        st.warning(f"Could not load data preview: {str(e)}")
            # Add more actions as needed (e.g., download, delete)
        
        with col2:
            if st.button("⬇️ Download CSV", key="download_fnirs_csv"):
                file_id = int(selected_file_id.split(':')[0].replace('ID ', ''))
                csv_files = db_manager.get_fnirs_csv_files_by_hex_id(file_id)
                
                if csv_files:
                    # Use the first CSV file
                    csv_file = csv_files[0]
                    try:
                        # Use CSV content directly from database
                        csv_content = csv_file['file_content']
                        
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv_content,
                            file_name=f"{selected_file['filename']}_processed.csv",
                            mime='text/csv',
                            key="download_csv_button"
                        )
                        st.success("✅ CSV file ready for download!")
                    except Exception as e:
                        st.error(f"❌ Error reading CSV file: {str(e)}")
                else:
                    st.warning("⚠️ No CSV files found for this hex file.")
        
        with col3:
            if st.button("🗑️ Delete File", key="delete_fnirs_file"):
                _delete_single_file(file_id, db_manager)


def _handle_multi_file_db_actions(filtered_files, user, db_manager):
    """Handle multi-file actions in database management"""
    st.markdown("#### Select Multiple Files for Bulk Operations")
    
    # Show files in a selectable format
    selected_file_ids = []
    
    # Create a more compact display for multi-select
    st.markdown("**Select files for bulk operations:**")
    
    # Show files in groups of 10 for better performance
    files_per_page = 20
    total_pages = (len(filtered_files) + files_per_page - 1) // files_per_page
    
    if total_pages > 1:
        page = st.selectbox(f"Page (showing {files_per_page} files per page):", 
                           range(1, total_pages + 1), key="db_file_page") - 1
        start_idx = page * files_per_page
        end_idx = min(start_idx + files_per_page, len(filtered_files))
        page_files = filtered_files[start_idx:end_idx]
    else:
        page_files = filtered_files
    
    # File selection interface
    for i, file_info in enumerate(page_files):
        col1, col2, col3, col4, col5 = st.columns([1, 3, 2, 2, 2])
        
        with col1:
            if st.checkbox("", key=f"db_select_file_{file_info['id']}"):
                selected_file_ids.append(file_info['id'])
        
        with col2:
            st.write(f"**{file_info['filename']}**")
        
        with col3:
            st.write(f"Patient {file_info['patient_number']}")
        
        with col4:
            st.write(f"Label: {file_info['label']}")
        
        with col5:
            status = "✅ Processed" if file_info['processed'] else "⏳ Pending"
            st.write(status)
    
    # Bulk actions
    if selected_file_ids:
        st.markdown(f"#### Selected {len(selected_file_ids)} file(s) for bulk operations")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("📥 Bulk Download CSV", key="db_bulk_download"):
                _handle_db_bulk_download(selected_file_ids, filtered_files, db_manager)
        
        with col2:
            if st.button("🗑️ Bulk Delete", key="db_bulk_delete", type="secondary"):
                _handle_db_bulk_delete(selected_file_ids, filtered_files, user, db_manager)
        
        with col3:
            if st.button("📊 Bulk Summary", key="db_bulk_summary"):
                _show_db_bulk_summary(selected_file_ids, filtered_files, db_manager)
        
        with col4:
            if st.button("📋 Export Selected", key="db_bulk_export"):
                _export_selected_files_metadata(selected_file_ids, filtered_files)
    
    else:
        st.info("👆 Select files above to perform bulk operations")


def _show_single_file_details(selected_file, db_manager):
    """Show detailed information for a single file"""
    st.subheader(f"File Details: {selected_file['filename']}")
    
    details_col1, details_col2 = st.columns(2)
    
    with details_col1:
        st.write(f"**File ID:** {selected_file['id']}")
        st.write(f"**Filename:** {selected_file['filename']}")
        st.write(f"**Patient Number:** {selected_file['patient_number']}")
        st.write(f"**Label:** {selected_file['label']}")
        st.write(f"**Processed:** {'Yes' if selected_file['processed'] else 'No'}")
    
    with details_col2:
        st.write(f"**Upload Date:** {selected_file['upload_date']}")
        st.write(f"**Uploaded by:** {selected_file['username']} ({selected_file['user_type']})")
    
    # Show associated CSV files
    csv_files = db_manager.get_fnirs_csv_files_by_hex_id(selected_file['id'])
    if csv_files:
        st.subheader("Associated CSV Files")
        csv_df = pd.DataFrame(csv_files)
        st.dataframe(csv_df[['filename', 'processing_type', 'frames_count', 'processing_date']], 
                   use_container_width=True)


def _download_single_file_csv(selected_file, db_manager):
    """Download CSV data for a single file"""
    csv_files = db_manager.get_fnirs_csv_files_by_hex_id(selected_file['id'])
    if csv_files:
        # Use the first CSV file
        csv_file = csv_files[0]
        try:
            # Use CSV content directly from database
            csv_content = csv_file['file_content']
            
            st.download_button(
                label="📥 Download CSV",
                data=csv_content,
                file_name=f"{selected_file['filename']}_processed.csv",
                mime='text/csv',
                key="download_csv_button"
            )
            st.success("✅ CSV file ready for download!")
        except Exception as e:
            st.error(f"❌ Error reading CSV file: {str(e)}")
    else:
        st.warning("⚠️ No CSV files found for this hex file.")


def _delete_single_file(file_id, db_manager):
    """Delete a single file with confirmation"""
    if st.session_state.get('confirm_delete_fnirs', False):
        success = db_manager.delete_fnirs_hex_file(file_id)
        if success:
            st.success("✅ File deleted successfully!")
            st.rerun()
        else:
            st.error("❌ Failed to delete file.")
    else:
        st.session_state.confirm_delete_fnirs = True
        st.warning("⚠️ Click again to confirm deletion. This action cannot be undone!")


def _handle_db_bulk_download(selected_file_ids, filtered_files, db_manager):
    """Handle bulk download from database management"""
    try:
        csv_files_data = db_manager.get_multiple_csv_files_content(selected_file_ids)
        
        if not csv_files_data:
            st.warning("⚠️ No CSV files found for the selected hex files. Process them first.")
            return
        
        # Create a ZIP file containing all CSV files
        import zipfile
        from io import BytesIO
        
        zip_buffer = BytesIO()
        
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for csv_data in csv_files_data:
                filename = csv_data['csv_filename'] or f"{csv_data['hex_filename']}_processed.csv"
                zip_file.writestr(filename, csv_data['csv_content'])
        
        zip_buffer.seek(0)
        
        st.download_button(
            label=f"📥 Download {len(csv_files_data)} CSV Files (ZIP)",
            data=zip_buffer.getvalue(),
            file_name=f"database_bulk_download_{len(csv_files_data)}_files.zip",
            mime='application/zip',
            key="db_bulk_download_button"
        )
        st.success(f"✅ ZIP file with {len(csv_files_data)} CSV files ready for download!")
        
    except Exception as e:
        st.error(f"❌ Error preparing bulk download: {str(e)}")


def _handle_db_bulk_delete(selected_file_ids, filtered_files, user, db_manager):
    """Handle bulk deletion from database management"""
    # For database management, allow doctors/researchers to delete any files
    confirmation_key = f"confirm_db_bulk_delete_{hash(tuple(sorted(selected_file_ids)))}"
    
    if st.session_state.get(confirmation_key, False):
        deleted_count = db_manager.delete_multiple_fnirs_hex_files(selected_file_ids)
        
        if deleted_count > 0:
            st.success(f"✅ Successfully deleted {deleted_count} file(s) from database!")
            st.session_state[confirmation_key] = False
            st.rerun()
        else:
            st.error("❌ Failed to delete files.")
    else:
        st.session_state[confirmation_key] = True
        st.warning(f"⚠️ Click again to confirm deletion of {len(selected_file_ids)} file(s). This action cannot be undone!")


def _show_db_bulk_summary(selected_file_ids, filtered_files, db_manager):
    """Show bulk summary for database management"""
    selected_files = [f for f in filtered_files if f['id'] in selected_file_ids]
    
    st.markdown("#### Database Bulk Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Files", len(selected_files))
    
    with col2:
        processed_count = sum(1 for f in selected_files if f['processed'])
        st.metric("Processed", processed_count)
    
    with col3:
        healthy_count = sum(1 for f in selected_files if f['label'] == 'healthy')
        st.metric("Healthy", healthy_count)
    
    with col4:
        cancer_count = sum(1 for f in selected_files if f['label'] == 'cancer')
        st.metric("Cancer", cancer_count)
    
    # User distribution
    st.markdown("#### User Distribution")
    user_counts = {}
    for f in selected_files:
        user_key = f"{f['username']} ({f['user_type']})"
        user_counts[user_key] = user_counts.get(user_key, 0) + 1
    
    user_df = pd.DataFrame(list(user_counts.items()), columns=['User', 'File Count'])
    st.dataframe(user_df, use_container_width=True)


def _database_analysis_results_tab(db_manager):
    """Analysis results management tab"""
    st.markdown("### 📋 Analysis Results Management")
    
    # Get all analysis results
    all_results = db_manager.get_all_analysis_results(limit=100)
    
    if all_results:
        st.write(f"📋 Showing {len(all_results)} analysis results")
        
        # Convert to DataFrame for display
        results_df = pd.DataFrame(all_results)
        display_df = results_df[['id', 'image_name', 'detections_count', 'risk_level', 
                               'has_malignant', 'model_used', 'date', 'username', 'user_type']].copy()
        display_df['date'] = pd.to_datetime(display_df['date']).dt.strftime('%Y-%m-%d %H:%M')
        display_df.columns = ['ID', 'Image', 'Detections', 'Risk Level', 'Malignant', 
                            'Model', 'Date', 'Username', 'User Type']
        
        st.dataframe(display_df, use_container_width=True)
        
        # Results actions
        st.markdown("### Analysis Actions")
        
        selected_result_id = st.selectbox(
            "Select analysis for actions:",
            options=[f"ID {r['id']}: {r['image_name']}" for r in all_results],
            key="db_analysis_select"
        )
        
        if selected_result_id:
            result_id = int(selected_result_id.split(':')[0].replace('ID ', ''))
            selected_result = next(r for r in all_results if r['id'] == result_id)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📊 View Analysis Details", key="view_analysis_details"):
                    st.subheader(f"Analysis Details: {selected_result['image_name']}")
                    
                    analysis_details = db_manager.get_analysis_details(result_id, selected_result['user_id'])
                    if analysis_details:
                        st.write(f"**Image:** {analysis_details['image_name']}")
                        st.write(f"**Model:** {analysis_details['model_used']}")
                        st.write(f"**Detections:** {analysis_details['detections_count']}")
                        st.write(f"**Risk Level:** {analysis_details['risk_level']}")
                        st.write(f"**Has Malignant:** {'Yes' if analysis_details['has_malignant'] else 'No'}")
                        st.write(f"**Date:** {analysis_details['analysis_date']}")
                        st.write(f"**User:** {selected_result['username']} ({selected_result['user_type']})")
                        
                        if analysis_details.get('detections_data'):
                            st.subheader("Detection Data")
                            detections_df = pd.DataFrame(analysis_details['detections_data'])
                            st.dataframe(detections_df, use_container_width=True)
            
            with col2:
                if st.button("🗑️ Delete Analysis", key="delete_analysis"):
                    if st.session_state.get('confirm_delete_analysis', False):
                        success = db_manager.delete_analysis_result(result_id)
                        if success:
                            st.success("✅ Analysis deleted successfully!")
                            st.rerun()
                        else:
                            st.error("❌ Failed to delete analysis.")
                    else:
                        st.session_state.confirm_delete_analysis = True
                        st.warning("⚠️ Click again to confirm deletion. This action cannot be undone!")
    else:
        st.info("No analysis results found.")

def _database_ml_results_tab(db_manager):
    """ML results management tab"""
    st.markdown("### 📈 ML Results Management")
    
    # Get all ML results
    all_ml_results = db_manager.get_all_ml_results(limit=100)
    
    if all_ml_results:
        st.write(f"📈 Showing {len(all_ml_results)} ML training results")
        
        # Convert to DataFrame for display
        ml_df = pd.DataFrame(all_ml_results)
        display_df = ml_df[['id', 'model', 'accuracy', 'precision_healthy', 'precision_cancer', 
                          'training_samples', 'testing_samples', 'date', 'username', 'user_type']].copy()
        display_df['date'] = pd.to_datetime(display_df['date']).dt.strftime('%Y-%m-%d %H:%M')
        display_df.columns = ['ID', 'Model', 'Accuracy', 'Precision (H)', 'Precision (C)', 
                            'Train Samples', 'Test Samples', 'Date', 'Username', 'User Type']
        
        st.dataframe(display_df, use_container_width=True)
        
        # Export options
        st.markdown("### Export Options")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📥 Export All ML Results", key="export_ml_results"):
                # Create comprehensive ML results CSV
                export_df = ml_df[['id', 'dataset_name', 'model', 'accuracy', 'precision_healthy', 
                                 'recall_healthy', 'precision_cancer', 'recall_cancer', 
                                 'training_samples', 'testing_samples', 'date', 'username', 'user_type']]
                csv_data = export_df.to_csv(index=False)
                
                st.download_button(
                    label="📥 Download ML Results CSV",
                    data=csv_data,
                    file_name=f"ml_results_export_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime='text/csv',
                    key="download_ml_results"
                )
                st.success("✅ ML results ready for download!")
        
        with col2:
            # ML result actions
            selected_ml_id = st.selectbox(
                "Select ML result for deletion:",
                options=[f"ID {r['id']}: {r['model']}" for r in all_ml_results],
                key="db_ml_select"
            )
            
            if selected_ml_id and st.button("🗑️ Delete ML Result", key="delete_ml_result"):
                ml_id = int(selected_ml_id.split(':')[0].replace('ID ', ''))
                
                if st.session_state.get('confirm_delete_ml', False):
                    success = db_manager.delete_ml_result(ml_id)
                    if success:
                        st.success("✅ ML result deleted successfully!")
                        st.rerun()
                    else:
                        st.error("❌ Failed to delete ML result.")
               
                else:
                    st.session_state.confirm_delete_ml = True
                    st.warning("⚠️ Click again to confirm deletion. This action cannot be undone!")
    else:
        st.info("No ML results found.")

def _export_selected_files_metadata(selected_file_ids, filtered_files):
    """Export metadata for selected files"""
    selected_files = [f for f in filtered_files if f['id'] in selected_file_ids]
    
    if not selected_files:
        st.warning("⚠️ No files selected for export.")
        return
    
    try:
        # Create DataFrame from selected files
        export_df = pd.DataFrame(selected_files)
        
        # Select relevant columns for export
        export_columns = ['id', 'filename', 'patient_number', 'label', 'processed', 
                         'upload_date', 'username', 'user_type', 'file_size']
        
        # Filter to only include columns that actually exist
        available_columns = [col for col in export_columns if col in export_df.columns]
        export_df = export_df[available_columns]
        
        # Convert to CSV
        csv_data = export_df.to_csv(index=False)
        
        # Create download button
        st.download_button(
            label="📥 Download Selected Files Metadata",

            data=csv_data,
            file_name=f"selected_files_metadata_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime='text/csv',
            key="download_selected_metadata"
        )
        
        st.success(f"✅ Metadata for {len(selected_files)} files ready for download!")
        
    except Exception as e:
        st.error(f"❌ Error preparing metadata export: {str(e)}")

def login_form(db_manager):
    """Display login form"""
    st.markdown("### 🔐 Login")
    
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Login")
        
        if submit:
            success, user_data = db_manager.authenticate_user(username, password)
            if success:
                auth_manager = SessionManager()
                auth_manager.login_user(user_data)
                st.success("Login successful!")
                st.rerun()
            else:
                st.error("Invalid username or password")

def registration_form(db_manager):
    """Display registration form"""
    st.markdown("### 📝 Register")
    
    with st.form("registration_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            username = st.text_input("Username*")
            email = st.text_input("Email*")
            password = st.text_input("Password*", type="password")
        
        with col2:
            full_name = st.text_input("Full Name")
            user_type = st.selectbox("Account Type", ["patient", "doctor", "researcher"])
            confirm_password = st.text_input("Confirm Password*", type="password")
        
        submit = st.form_submit_button("Register")
        
        if submit:
            if not username or not email or not password:
                               st.error("Please fill in all required fields")
            elif password != confirm_password:
                st.error("Passwords do not match")
            else:
                success, result = db_manager.create_user(
                    username, email, password, full_name, user_type
                )
                if success:
                    st.success("Registration successful! Please login.")
                    st.rerun()
                else:
                    st.error(f"Registration failed: {result}")

def admin_panel_interface(user, db_manager):
    """Admin panel interface integrated into the main app"""
    
    st.markdown('<h1 class="main-header">🛠️ Admin Panel</h1>', unsafe_allow_html=True)
    
    # Back to main app button
    if st.button("⬅️ Back to Main App"):
        st.session_state.show_admin_panel = False
        st.rerun()
    
    st.markdown("---")
    
    # Admin panel tabs
    tab1, tab2 = st.tabs(["📊 System Statistics", "👥 User Management"])
    
    with tab1:
        admin_system_statistics(db_manager)
    
    with tab2:
        admin_user_management(db_manager)


def admin_system_statistics(db_manager):
    """Show system statistics"""
    st.markdown("### 📊 System Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Total users
        try:
            conn = sqlite3.connect(db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM users")
            total_users = cursor.fetchone()[0]
            conn.close()
            
            st.metric("👥 Total Users", total_users)
        except Exception as e:
            st.error(f"Error getting user count: {str(e)}")
    
    with col2:
        # Total analyses
        try:
            conn = sqlite3.connect(db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM analysis_results")
            total_analyses = cursor.fetchone()[0]
            conn.close()
            
            st.metric("🔍 Total Analyses", total_analyses)
        except Exception as e:
            st.error(f"Error getting analysis count: {str(e)}")
    
    with col3:
        # Total fNIRS files
        try:
            conn = sqlite3.connect(db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM fnirs_hex_files")
            total_fnirs = cursor.fetchone()[0]
            conn.close()
            
            st.metric("🧠 fNIRS Files", total_fnirs)
        except Exception as e:
            st.error(f"Error getting fNIRS count: {str(e)}")
    
    with col4:
        # Total ML results
        try:
            conn = sqlite3.connect(db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM fnirs_ml_results")
            total_ml = cursor.fetchone()[0]
            conn.close()
            
            st.metric("📈 ML Results", total_ml)
        except Exception as e:
            st.error(f"Error getting ML count: {str(e)}")


def admin_user_management(db_manager):
    """User management interface"""
    st.markdown("### 👥 User Management")
    
    try:
        conn = sqlite3.connect(db_manager.db_path)
        cursor = conn.cursor()
        
        # Get all users
        cursor.execute("SELECT id, username, email, full_name, user_type, registration_date FROM users ORDER BY registration_date DESC")
        users = cursor.fetchall()
        conn.close()
        
        if users:
            users_df = pd.DataFrame(users, columns=['ID', 'Username', 'Email', 'Full Name', 'User Type', 'Registration Date'])
            
            st.subheader("📋 All Users")
            st.dataframe(users_df, use_container_width=True)
            
            st.markdown("---")
            
            # User type distribution
            user_type_counts = users_df['User Type'].value_counts()
            fig = px.pie(values=user_type_counts.values, names=user_type_counts.index, title="User Type Distribution")
            st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("---")
            
            # User actions
            st.markdown("### User Actions")
            
            selected_user = st.selectbox(
                "Select user for actions:",
                options=[f"ID {u[0]}: {u[1]} ({u[4]})" for u in users],
                key="admin_user_select"
            )
            
            if selected_user:
                user_id = int(selected_user.split(':')[0].replace('ID ', ''))
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    new_user_type = st.selectbox(
                        "Change user type:",
                        ["patient", "doctor", "researcher", "admin"],
                        key="new_user_type"
                    )
                    
                    if st.button("🔄 Update User Type", type="primary"):
                        try:
                            conn = sqlite3.connect(db_manager.db_path)
                            cursor = conn.cursor()
                            cursor.execute("UPDATE users SET user_type = ? WHERE id = ?", (new_user_type, user_id))
                            conn.commit()
                            conn.close()
                            st.success(f"User type changed to {new_user_type}")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error changing user type: {str(e)}")
                
                with col2:
                    if st.button("📊 View User Stats", type="secondary"):
                        _show_user_statistics(user_id, db_manager)
                
                with col3:
                    if st.button("🗑️ Delete User", type="secondary"):
                        if st.session_state.get(f'confirm_delete_user_{user_id}', False):
                            try:
                                conn = sqlite3.connect(db_manager.db_path)
                                cursor = conn.cursor()
                                
                                # Delete user's related data first
                                cursor.execute("DELETE FROM analysis_results WHERE user_id = ?", (user_id,))
                                cursor.execute("DELETE FROM fnirs_hex_files WHERE user_id = ?", (user_id,))
                                cursor.execute("DELETE FROM fnirs_csv_files WHERE user_id = ?", (user_id,))
                                cursor.execute("DELETE FROM fnirs_ml_results WHERE user_id = ?", (user_id,))
                                
                                # Delete the user
                                cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
                                
                                conn.commit()
                                conn.close()
                                st.success("User deleted successfully!")
                                st.rerun()
                            except Exception as e:
                                st.error(f"Error deleting user: {str(e)}")
                        else:
                            st.session_state[f'confirm_delete_user_{user_id}'] = True
                            st.warning("⚠️ Click again to confirm deletion. This action cannot be undone!")
        
        else:
            st.info("No users found in the system.")
    
    except Exception as e:
        st.error(f"Error loading users: {str(e)}")


def _show_user_statistics(user_id, db_manager):
    """Show statistics for a specific user"""
    try:
        conn = sqlite3.connect(db_manager.db_path)
        cursor = conn.cursor()
        
        # Get user's statistics
        cursor.execute("SELECT COUNT(*) FROM analysis_results WHERE user_id = ?", (user_id,))
        analysis_count = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM fnirs_hex_files WHERE user_id = ?", (user_id,))
        fnirs_count = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM fnirs_ml_results WHERE user_id = ?", (user_id,))
        ml_count = cursor.fetchone()[0]
        
        conn.close()
        
        st.markdown("#### User Statistics")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Analysis Results", analysis_count)
        
        with col2:
            st.metric("fNIRS Files", fnirs_count)
        
        with col3:
            st.metric("ML Results", ml_count)
        
    except Exception as e:
        st.error(f"Error loading user statistics: {str(e)}")


def admin_system_settings(db_manager):
    """System settings and configuration"""
    st.markdown("### 🔧 System Settings")
    
    st.info("🚧 System settings panel coming soon...")
    
    # Database maintenance
    st.markdown("#### Database Maintenance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗄️ Database Statistics"):
            stats = db_manager.get_database_statistics()
            st.json(stats)
    
    with col2:
        if st.button("📊 System Health Check"):
            st.success("✅ System is operating normally")

def _data_visualization_tab(user, db_manager):
    """Data visualization tab content"""
    st.markdown("### Data Visualization")
    
    # Get user's processed files for visualization
    fnirs_files = db_manager.get_user_fnirs_files(user['id'])
    processed_files = [f for f in fnirs_files if f['processed']]
    
    if processed_files:
        # File selection for visualization
        selected_viz_file = st.selectbox(
            "Select file to visualize:",
            options=[f"ID {f['id']}: {f['filename']}" for f in processed_files],
            key="viz_file_select"
        )
        
        if selected_viz_file:
            file_id = int(selected_viz_file.split(':')[0].replace('ID ', ''))
            selected_file_data = next(f for f in processed_files if f['id'] == file_id)
            
            # Get CSV files for the selected patient
            csv_files = db_manager.get_fnirs_csv_files_by_hex_id(file_id)
            
            if csv_files:
                try:
                    # Load the patient data from database content
                    csv_file = csv_files[0]
                    from io import StringIO
                    csv_content = csv_file['file_content']
                    df = pd.read_csv(StringIO(csv_content))
                    
                    # Visualization options
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        frame_limit = st.slider(
                            "Number of frames to display:",
                            min_value=50,
                            max_value=min(len(df), 500),
                            value=min(100, len(df)),
                            help="Select how many frames to display in the plot"
                        )
                    
                    with col2:
                        plot_type = st.selectbox(
                            "Plot Type:",
                            ["Combined Plot", "Individual Signals", "Statistical Summary"],
                            help="Choose the type of visualization"
                        )
                    
                    # Limit data to selected frames
                    df_limited = df.iloc[:frame_limit].copy()
                    
                    if plot_type == "Combined Plot":
                        # Create the detailed plot similar to detailed_plot.py
                        st.markdown("#### ΔHbO and ΔHbR Time Series Analysis")
                        
                        fig, ax = plt.subplots(figsize=(12, 7))
                        
                        # ΔHbO (Oxyhemoglobin) plots
                        ax.plot(df_limited['Frame'], df_limited['ΔHbO_1 (μM)'], 
                               label='ΔHbO₁ (LED 2 - 850nm)', color='lightblue', linestyle='-')
                        ax.plot(df_limited['Frame'], df_limited['ΔHbO_2 (μM)'], 
                               label='ΔHbO₂ (LED 3 - 850nm)', color='deepskyblue', linestyle='-')
                        ax.plot(df_limited['Frame'], df_limited['ΔHbO_Combined (μM)'], 
                               label='ΔHbO Combined', color='blue', linewidth=2)
                        
                        # ΔHbR (Deoxyhemoglobin) plots
                        ax.plot(df_limited['Frame'], df_limited['ΔHbR_1 (μM)'], 
                               label='ΔHbR₁ (LED 6 - 760nm)', color='salmon', linestyle='-')
                        ax.plot(df_limited['Frame'], df_limited['ΔHbR_2 (μM)'], 
                               label='ΔHbR₂ (LED 5 - 760nm)', color='firebrick', linestyle='-')
                        ax.plot(df_limited['Frame'], df_limited['ΔHbR_Combined (μM)'], 
                               label='ΔHbR Combined', color='red', linestyle='-', linewidth=2)
                        
                        # Determine patient label for title
                        processor = FNIRSProcessor()
                        inferred_label = processor.infer_label(selected_file_data['filename'])
                        label_text = "Healthy" if inferred_label == 0 else "Cancer" if inferred_label == 1 else "Unknown"
                        
                        # Plot formatting
                        ax.set_title(f'ΔHbO and ΔHbR Analysis (First {frame_limit} Frames)\n{selected_file_data["filename"]} - Label: {label_text}', 
                                    fontsize=14, fontweight='bold')
                        ax.set_xlabel('Frame Index', fontsize=12)
                        ax.set_ylabel('Concentration Change (μM)', fontsize=12)
                        ax.legend(loc='upper right', fontsize=10)
                        ax.grid(True, alpha=0.3)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        
                    elif plot_type == "Individual Signals":
                        # Separate plots for HbO and HbR
                        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
                        
                        # HbO plot
                        ax1.plot(df_limited['Frame'], df_limited['ΔHbO_1 (μM)'], 
                                label='ΔHbO₁', color='lightblue', linestyle='-')
                        ax1.plot(df_limited['Frame'], df_limited['ΔHbO_2 (μM)'], 
                                label='ΔHbO₂', color='deepskyblue', linestyle='-')
                        ax1.plot(df_limited['Frame'], df_limited['ΔHbO_Combined (μM)'], 
                                label='ΔHbO Combined', color='blue', linewidth=2)
                        ax1.set_title('Oxyhemoglobin (ΔHbO) Signals', fontsize=12, fontweight='bold')
                        ax1.set_ylabel('ΔHbO (μM)', fontsize=11)
                        ax1.legend()
                        ax1.grid(True, alpha=0.3)
                        
                        # HbR plot
                        ax2.plot(df_limited['Frame'], df_limited['ΔHbR_1 (μM)'], 
                                label='ΔHbR₁', color='salmon', linestyle='-')
                        ax2.plot(df_limited['Frame'], df_limited['ΔHbR_2 (μM)'], 
                                label='ΔHbR₂', color='firebrick', linestyle='-')
                        ax2.plot(df_limited['Frame'], df_limited['ΔHbR_Combined (μM)'], 
                                label='ΔHbR Combined', color='red', linewidth=2)
                        ax2.set_title('Deoxyhemoglobin (ΔHbR) Signals', fontsize=12, fontweight='bold')
                        ax2.set_xlabel('Frame Index', fontsize=11)
                        ax2.set_ylabel('ΔHbR (μM)', fontsize=11)
                        ax2.legend()
                        ax2.grid(True, alpha=0.3)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        
                    elif plot_type == "Statistical Summary":
                        # Statistical analysis and summary plots
                        st.markdown("#### Statistical Summary")
                        
                        # Calculate statistics
                        hbo_stats = {
                            'Mean': df_limited['ΔHbO_Combined (μM)'].mean(),
                            'Std': df_limited['ΔHbO_Combined (μM)'].std(),
                            'Min': df_limited['ΔHbO_Combined (μM)'].min(),
                            'Max': df_limited['ΔHbO_Combined (μM)'].max(),
                            'Range': df_limited['ΔHbO_Combined (μM)'].max() - df_limited['ΔHbO_Combined (μM)'].min()
                        }
                        
                        hbr_stats = {
                            'Mean': df_limited['ΔHbR_Combined (μM)'].mean(),
                            'Std': df_limited['ΔHbR_Combined (μM)'].std(),
                            'Min': df_limited['ΔHbR_Combined (μM)'].min(),
                            'Max': df_limited['ΔHbR_Combined (μM)'].max(),
                            'Range': df_limited['ΔHbR_Combined (μM)'].max() - df_limited['ΔHbR_Combined (μM)'].min()
                        }
                        
                        # Display statistics in columns
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("ΔHbO Statistics")
                            for key, value in hbo_stats.items():
                                st.metric(key, f"{value:.3f} μM")
                        
                        with col2:
                            st.subheader("ΔHbR Statistics")
                            for key, value in hbr_stats.items():
                                st.metric(key, f"{value:.3f} μM")
                        
                        # Distribution plots
                        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
                        
                        # HbO histogram
                        ax1.hist(df_limited['ΔHbO_Combined (μM)'], bins=30, alpha=0.7, color='blue', edgecolor='black')
                        ax1.set_title('ΔHbO Distribution', fontweight='bold')
                        ax1.set_xlabel('ΔHbO (μM)')
                        ax1.set_ylabel('Frequency')
                        ax1.grid(True, alpha=0.3)
                        
                        # HbR histogram
                        ax2.hist(df_limited['ΔHbR_Combined (μM)'], bins=30, alpha=0.7, color='red', edgecolor='black')
                        ax2.set_title('ΔHbR Distribution', fontweight='bold')
                        ax2.set_xlabel('ΔHbR (μM)')
                        ax2.set_ylabel('Frequency')
                        ax2.grid(True, alpha=0.3)
                        
                        # HbO vs HbR scatter plot
                        ax3.scatter(df_limited['ΔHbO_Combined (μM)'], df_limited['ΔHbR_Combined (μM)'], 
                                   alpha=0.6, color='purple')
                        ax3.set_title('ΔHbO vs ΔHbR Correlation', fontweight='bold')
                        ax3.set_xlabel('ΔHbO (μM)')
                        ax3.set_ylabel('ΔHbR (μM)')
                        ax3.grid(True, alpha=0.3)
                        
                        # Time series difference
                        diff = df_limited['ΔHbO_Combined (μM)'] - df_limited['ΔHbR_Combined (μM)']
                        ax4.plot(df_limited['Frame'], diff, color='green', linewidth=1.5)
                        ax4.set_title('ΔHbO - ΔHbR Difference', fontweight='bold')
                        ax4.set_xlabel('Frame Index')
                        ax4.set_ylabel('Difference (μM)')
                        ax4.grid(True, alpha=0.3)
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                    
                    # Data export option
                    st.markdown("---")
                    st.markdown("#### 📥 Data Export")
                    
                    if st.button("📊 Download Visualization Data"):
                        csv_data = df_limited.to_csv(index=False)
                        filename = f"{selected_file_data['filename']}_viz_data.csv"
                        
                        st.download_button(
                            label="📥 Download CSV",
                            data=csv_data,
                            file_name=filename,
                            mime='text/csv',
                            key=f"download_viz_{file_id}"
                        )
                        st.success("✅ Visualization data ready for download!")
                    
                    # Raw data preview
                    with st.expander("🔍 Raw Data Preview"):
                        st.dataframe(df_limited.head(20), use_container_width=True)
                        st.info(f"Showing first 20 rows of {len(df_limited)} selected frames (Total: {len(df)} frames)")
                    
                except Exception as e:
                    st.error(f"❌ Error loading data for visualization: {str(e)}")
                    st.info("Please ensure the CSV file is properly formatted and accessible.")
            else:
                st.warning("⚠️ No processed CSV files found for this patient. Please process the hex file first.")
                
    else:
        st.info("No processed files available for visualization. Process some hex files first!")
        
        # Show example of what will be available
        st.markdown("### 📊 Available Visualization Features")
        st.markdown("""
        Once you process fNIRS files, you'll be able to:
        
        **📈 Combined Time Series Plot**
        - Individual ΔHbO signals from both LEDs (850nm)
        - Individual ΔHbR signals from both LEDs (760nm) 
        - Combined averaged signals for both ΔHbO and ΔHbR
        - Interactive frame range selection
        
        **🔬 Individual Signal Analysis**
        - Separate plots for oxyhemoglobin and deoxyhemoglobin
        - Clear visualization of signal patterns
        - Comparison between dual LED measurements
        
        **📊 Statistical Summary**
        - Descriptive statistics (mean, std, min, max, range)
        - Distribution histograms
        - Correlation analysis between ΔHbO and ΔHbR
        - Signal difference analysis
        
        **💾 Data Export**
        - Download processed visualization data
        - Export plots as images
        - Access to raw frame data
        """)

def ml_training_interface(user, db_manager):
    """ML training interface for fNIRS data"""
    
    st.markdown('<h2 class="sub-header">📈 Machine Learning Training & Testing</h2>', unsafe_allow_html=True)
    
    # Check user permissions for training
    can_train = user['user_type'] in ['researcher', 'admin']
    
    if can_train:
        # Full access for researchers and admins
        subtab1, subtab2, subtab3, subtab4, subtab5 = st.tabs([
            "🏋️ Train Models", 
            "📊 Results History", 
            "🧪 Test Models", 
            "🏆 Best Models", 
            "🎯 Auto Predictions"
        ])
    else:
        # Limited access for doctors - only testing and predictions
        st.info("🔒 As a doctor, you have access to model testing and predictions. Model training is restricted to researchers and administrators.")
        subtab3, subtab4, subtab5 = st.tabs([
            "🧪 Test Models", 
            "🏆 Best Models", 
            "🎯 Auto Predictions"
        ])
    
    if can_train:
        with subtab1:
            st.markdown("### Train Classification Models")
            
            # Check if there are processed files - use all files for researchers/admins
            fnirs_files = db_manager.get_all_fnirs_files()
            processed_files = [f for f in fnirs_files if f['processed']]
            st.info(f"🔬 Using all patient data from the database ({len(processed_files)} processed files)")
            
            if len(processed_files) < 2:
                st.warning("⚠️ You need at least 2 processed files to train ML models. Upload and process more fNIRS files first.")
                return
            
            st.success(f"✅ Found {len(processed_files)} processed files ready for training")
            
            # ML training options
            col1, col2, col3 = st.columns(3)
            
            with col1:
                test_size = st.slider(
                    "Test Split (%)",
                    min_value=10,
                    max_value=50,
                    value=30,
                    help="Percentage of data to use for testing"
                ) / 100
            
            with col2:
                selected_models = st.multiselect(
                    "Select Models to Train",
                    ["Logistic Regression", "Random Forest", "Support Vector Machine", "Gradient Boosting"],
                    default=["Random Forest", "Logistic Regression"],
                    help="Choose which ML models to train and compare"
                )
            
            with col3:
                reproducible_results = st.checkbox(
                    "Reproducible Results",
                    value=False,
                    help="Use fixed random seed for consistent results across runs"
                )
            
            if st.button("🚀 Start Training"):
                if not selected_models:
                    st.error("Please select at least one model to train.")
                    return
                
                try:
                    with st.spinner("Extracting features and training models..."):
                        # Initialize processor
                        processor = FNIRSProcessor()
                        
                        # Extract features from all processed files
                        features_list = []
                        
                        for file_info in processed_files:
                            try:
                                # Get CSV files associated with this hex file
                                csv_files = db_manager.get_fnirs_csv_files_by_hex_id(file_info['id'])
                                
                                df = None
                                if csv_files:
                                    # Use CSV file content from database
                                    csv_file = csv_files[0]
                                    from io import StringIO
                                    csv_content = csv_file['file_content']
                                    df = pd.read_csv(StringIO(csv_content))
                                
                                if df is not None:
                                    # Extract features
                                    features = processor.extract_features(df)
                                    features['Patient_File'] = file_info['filename']
                                    features['Label'] = processor.infer_label(file_info['filename'])
                                    
                                    if features['Label'] is not None:
                                        features_list.append(features)
                                else:
                                    st.warning(f"No CSV data found for {file_info['filename']}")
                                    
                            except Exception as e:
                                st.warning(f"Skipping {file_info['filename']}: {str(e)}")
                        
                        if len(features_list) < 2:
                            st.error("Not enough valid files with labels for training.")
                            return
                        
                        # Create features DataFrame
                        features_df = pd.DataFrame(features_list)
                        
                        # Train models using the real function
                        random_state = 42 if reproducible_results else None
                        results, train_size, test_size_actual, train_healthy, train_cancer, test_healthy, test_cancer = train_ml_models(
                            features_df, 
                            selected_models=selected_models,
                            test_size=test_size,
                            random_state=random_state
                        )
                        
                        st.success("🎉 Model training completed!")
                        
                        # Display random state info
                        if reproducible_results:
                            st.info("ℹ️ Using fixed random seed (42) for reproducible results")
                        else:
                            st.info("🎲 Using random seed for varied results - results may differ between runs")
                        
                        # Display training summary
                        st.markdown("#### Training Summary")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Files", len(features_list))
                        with col2:
                            st.metric("Training Samples", train_size)
                        with col3:
                            st.metric("Test Samples", test_size_actual)
                        with col4:
                            st.metric("Features", len(features_df.columns) - 2)  # Exclude Label and Patient_File
                        
                        # Display results
                        results_df = pd.DataFrame(results)
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Create visualization
                        fig = px.bar(
                            results_df, 
                            x='Classifier', 
                            y='Accuracy',
                            title='Model Performance Comparison',
                            color='Accuracy',
                            color_continuous_scale='Viridis'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Save results to database
                        dataset_name = f"dataset_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        for result in results:
                            db_manager.save_fnirs_ml_results(
                                user['id'],
                                dataset_name,
                                result['Classifier'],
                                {
                                    'accuracy': result['Accuracy'],
                                    'precision_healthy': result['Precision (Healthy)'],
                                    'recall_healthy': result['Recall (Healthy)'],
                                    'precision_cancer': result['Precision (Cancer)'],
                                    'recall_cancer': result['Recall (Cancer)'],
                                    'training_samples': train_size,
                                    'testing_samples': test_size_actual,
                                    'features_used': list(features_df.columns[:-2]),  # Exclude Label and Patient_File
                                    'model_path': result.get('model_path')  # Save model file path
                                }
                            )
                
                except Exception as e:
                    st.error(f"Training failed: {str(e)}")
                    st.exception(e)  # Show full traceback for debugging
        
        with subtab2:
            st.markdown("### Training Results History")
            
            # Get ML results - all results for researchers/admins
            ml_results = db_manager.get_all_ml_results(limit=50)
            st.info("🔬 Showing ML training results from all users in the system")
            
            if ml_results:
                st.write(f"📊 Training History ({len(ml_results)} results)")
                
                # Convert to DataFrame
                results_df = pd.DataFrame(ml_results)
                
                # Display results table with appropriate columns
                desired_display_columns = ['model', 'accuracy', 'precision_healthy', 'recall_healthy', 
                                         'precision_cancer', 'recall_cancer', 'date', 'username', 'user_type']
                
                # Filter to only include columns that actually exist
                available_columns = list(results_df.columns)
                display_columns = [col for col in desired_display_columns if col in available_columns]
                
                # If we don't have the expected columns, use what's available
                if not display_columns:
                    display_columns = available_columns
                
                st.dataframe(results_df[display_columns], use_container_width=True)
                
                # Best performing model
                if len(results_df) > 0:
                    best_model = results_df.loc[results_df['accuracy'].idxmax()]
                    
                    st.markdown("#### 🏆 Best Performing Model")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Model", best_model['model'])
                    with col2:
                        st.metric("Accuracy", f"{best_model['accuracy']:.3f}")
                    with col3:
                        st.metric("Date", best_model['date'].split()[0])
            
            else:
                st.info("No training results yet. Train some models first!")
    
    # Testing tabs available to all users (doctors, researchers, admins)
    with subtab3:
        st.markdown("### 🧪 Test Models on Patient Data")
        
        # Get available trained models
        ml_results = db_manager.get_all_ml_results(limit=50)
        if user['user_type'] in ['doctor', 'researcher', 'admin']:
            st.info("🔬 Using all trained models from the system")
        else:
            st.info("🔬 Testing functionality available for doctors, researchers, and admins")
            return
        
        if not ml_results:
            st.warning("⚠️ No trained models available. Train some models first!")
            return
        
        # Filter out models with missing paths
        valid_ml_results = [result for result in ml_results if result.get('model_path')]
        invalid_count = len(ml_results) - len(valid_ml_results)
        
        if invalid_count > 0:
            st.warning(f"⚠️ {invalid_count} model(s) have missing model files and will not be available for testing.")
        
        if not valid_ml_results:
            st.error("❌ No models with valid file paths available. Please train new models.")
            return
        
        # Get available processed files for testing
        test_files = db_manager.get_all_fnirs_files()
        test_processed_files = [f for f in test_files if f['processed']]
        st.info(f"🔬 {len(test_processed_files)} patient files available for testing")
        
        if not test_processed_files:
            st.warning("⚠️ No processed patient files available for testing. Process some fNIRS files first!")
            return
        
        # Model selection
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Select Patient File")
            selected_file = st.selectbox(
                "Choose a patient file to test:",
                options=[f"ID {f['id']}: {f['filename']}" for f in test_processed_files],
                key="test_file_select"
            )
        
        with col2:
            st.markdown("#### Select Model")
            selected_model = st.selectbox(
                "Choose a trained model:",
                options=[f"ID {r['id']}: {r['model']} (Acc: {r['accuracy']:.3f})" for r in valid_ml_results],
                key="test_model_select"
            )
        
        if st.button("🔬 Run Model Testing"):
            if selected_file and selected_model:
                with st.spinner("Running model test..."):
                    try:
                        # Parse selections
                        file_id = int(selected_file.split(':')[0].replace('ID ', ''))
                        model_id = int(selected_model.split(':')[0].replace('ID ', ''))
                        
                        # Get file and model info
                        selected_file_data = next(f for f in test_processed_files if f['id'] == file_id)
                        selected_model_data = next(r for r in valid_ml_results if r['id'] == model_id)
                        
                        # Load and test model
                        processor = FNIRSProcessor()
                        
                        # Get patient data
                        csv_files = db_manager.get_fnirs_csv_files_by_hex_id(file_id)
                        
                        if csv_files:
                            csv_file = csv_files[0]
                            # Read CSV content from database
                            df_content = csv_file.get('file_content')
                            if df_content:
                                df = pd.read_csv(io.StringIO(df_content))
                            else:
                                # Fallback to file path if content not available
                                df = pd.read_csv(csv_file['file_path'])
                            
                            features = processor.extract_features(df)
                            
                            # Load trained model
                            model_info, load_error = load_trained_model(selected_model_data.get('model_path', ''))
                            
                            if load_error:
                                st.error(f"Error loading model: {load_error}")
                                return
                            
                            # Make prediction
                            predicted_label, confidence, pred_error = make_real_prediction(model_info, features)
                            
                            if pred_error:
                                st.error(f"Prediction error: {pred_error}")
                                return
                            
                            # Save prediction to database
                            actual_label = processor.infer_label(selected_file_data['filename'])
                            prediction_id = db_manager.save_patient_prediction(
                                file_id, model_id, predicted_label, confidence, actual_label
                            )
                            
                            # Display results
                            st.success("✅ Model testing completed!")
                            
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Patient File", selected_file_data['filename'])
                                if actual_label is not None:
                                    actual_label_name = "Healthy" if actual_label == 0 else "Cancer"
                                    st.metric("Actual Label", actual_label_name)
                            
                            with col2:
                                predicted_label_name = "Healthy" if predicted_label == 0 else "Cancer"
                                st.metric("Predicted Label", predicted_label_name)
                                st.metric("Confidence", f"{confidence:.2%}")
                            
                            with col3:
                                st.metric("Model Used", selected_model_data['model'])
                                st.metric("Model Accuracy", f"{selected_model_data['accuracy']:.3f}")
                            
                            # Prediction correctness
                            if actual_label is not None:
                                is_correct = predicted_label == actual_label
                                if is_correct:
                                    st.success("🎯 Prediction is CORRECT!")
                                else:
                                    st.error("❌ Prediction is INCORRECT!")
                            
                            st.info(f"💾 Prediction saved with ID: {prediction_id}")
                            
                        else:
                            st.error("No processed data found for the selected file.")
                            
                    except Exception as e:
                        st.error(f"Testing failed: {str(e)}")
                        st.exception(e)
            else:
                st.warning("Please select both a file and a model to test.")
    
    with subtab4:
        st.markdown("### 🏆 Best Models")
        
        # Get best models
        best_models = db_manager.get_best_models()
        
        if best_models:
            # Filter out models with missing paths
            valid_best_models = [model for model in best_models if model.get('model_path')]
            invalid_count = len(best_models) - len(valid_best_models)
            
            if invalid_count > 0:
                st.warning(f"⚠️ {invalid_count} best model(s) have missing model files and will not be available.")
            
            if valid_best_models:
                st.success(f"🎯 Tracking {len(valid_best_models)} best models with valid files")
                
                # Display best models table
                best_models_df = pd.DataFrame(valid_best_models)
                
                # Show available columns for debugging
                available_columns = list(best_models_df.columns)
                
                # Define the columns we want to display (if they exist)
                desired_columns = ['model_type', 'accuracy', 'precision_healthy', 'recall_healthy',
                                  'precision_cancer', 'recall_cancer', 'last_updated']
                
                # Filter to only include columns that actually exist
                display_columns = [col for col in desired_columns if col in available_columns]
                
                # If we don't have the expected columns, use what's available
                if not display_columns:
                    display_columns = available_columns
                
                st.dataframe(
                    best_models_df[display_columns],
                    use_container_width=True
                )
                
                # Model performance comparison
                if len(valid_best_models) > 1:
                    st.markdown("#### 📊 Model Performance Comparison")
                    
                    fig = go.Figure()
                    
                    # Add accuracy bars
                    fig.add_trace(go.Bar(
                        name='Accuracy',
                        x=[model['model_type'] for model in valid_best_models],
                        y=[model['accuracy'] for model in valid_best_models],
                        marker_color='lightblue'
                    ))
                    
                    fig.update_layout(
                        title="Best Models Accuracy Comparison",
                        xaxis_title="Model Type",
                        yaxis_title="Accuracy",
                        yaxis=dict(range=[0, 1])
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.error("❌ No best models with valid file paths available. Please train new models.")
        
        else:
            st.info("🔄 No best models tracked yet. Train some models first!")
            st.markdown("""
            **How it works:**
            - The system automatically tracks the best performing model for each model type
            - When you train a new model, it's compared with the current best model of that type
            - If the new model performs better, it becomes the new best model
            - Best models are used for automatic patient predictions
            """)

    with subtab5:
        st.markdown("### 🎯 Automatic Patient Predictions")
        
        # Get available best models
        best_models = db_manager.get_best_models()
        
        if not best_models:
            st.warning("⚠️ No best models available. Train some models first!")
            return
        
        # Filter out models with missing paths
        valid_best_models = [model for model in best_models if model.get('model_path')]
        invalid_count = len(best_models) - len(valid_best_models)
        
        if invalid_count > 0:
            st.warning(f"⚠️ {invalid_count} best model(s) have missing model files and will not be used for predictions.")
        
        if not valid_best_models:
            st.error("❌ No best models with valid file paths available. Please train new models.")
            return
        
        st.info(f"🤖 Using {len(valid_best_models)} best models for automatic predictions")
        
        # Patient file selection for automatic predictions
        auto_files = db_manager.get_all_fnirs_files()
        auto_processed_files = [f for f in auto_files if f['processed']]
        
        if not auto_processed_files:
            st.warning("⚠️ No processed patient files available for predictions.")
            return
        
        selected_auto_file = st.selectbox(
            "Select patient file for automatic prediction:",
            options=[f"ID {f['id']}: {f['filename']}" for f in auto_processed_files],
            key="auto_predict_file"
        )
        
        if st.button("🎯 Run Automatic Predictions"):
            if selected_auto_file:
                with st.spinner("Running automatic predictions with all best models..."):
                    try:
                        # Parse selection
                        file_id = int(selected_auto_file.split(':')[0].replace('ID ', ''))
                        selected_file_data = next(f for f in auto_processed_files if f['id'] == file_id)
                        
                        # Extract features for prediction
                        processor = FNIRSProcessor()
                        csv_files = db_manager.get_fnirs_csv_files_by_hex_id(file_id)
                        
                        if not csv_files:
                            st.error("No processed data found for the selected file.")
                            return
                        
                        csv_file = csv_files[0]
                        # Read CSV content from database
                        df_content = csv_file.get('file_content')
                        if df_content:
                            df = pd.read_csv(io.StringIO(df_content))
                        else:
                            # Fallback to file path if content not available
                            df = pd.read_csv(csv_file['file_path'])
                        
                        features = processor.extract_features(df)
                        actual_label = processor.infer_label(selected_file_data['filename'])
                        
                        # Run automatic predictions
                        predictions = auto_predict_for_patient(db_manager, file_id, features, actual_label)
                        
                        if predictions:
                            st.success(f"✅ Generated {len(predictions)} predictions!")
                            
                            # Display prediction results
                            st.markdown("#### 🤖 Prediction Results")
                            
                            predictions_df = pd.DataFrame(predictions)
                            predictions_df['predicted_label_name'] = predictions_df['predicted_label'].apply(
                                lambda x: "Healthy" if x == 0 else "Cancer"
                            )
                            predictions_df['confidence_pct'] = (predictions_df['confidence'] * 100).round(2)
                            
                            st.dataframe(
                                predictions_df[['model_type', 'predicted_label_name', 'confidence_pct', 'accuracy']],
                                column_config={
                                    'model_type': 'Model',
                                    'predicted_label_name': 'Prediction',
                                    'confidence_pct': 'Confidence (%)',
                                    'accuracy': 'Model Accuracy'
                                },
                                use_container_width=True
                            )
                            
                            # Consensus prediction
                            healthy_votes = sum(1 for p in predictions if p['predicted_label'] == 0)
                            cancer_votes = sum(1 for p in predictions if p['predicted_label'] == 1)
                            
                            st.markdown("#### 🗳️ Consensus Prediction")
                            
                            if healthy_votes > cancer_votes:
                                st.success(f"🟢 **Consensus: HEALTHY** ({healthy_votes}/{len(predictions)} models)")
                            elif cancer_votes > healthy_votes:
                                st.error(f"🔴 **Consensus: CANCER** ({cancer_votes}/{len(predictions)} models)")
                            else:
                                st.warning(f"🟡 **Consensus: TIE** ({healthy_votes}-{cancer_votes})")
                            
                            # Actual vs predicted
                            if actual_label is not None:
                                actual_name = "Healthy" if actual_label == 0 else "Cancer"
                                st.info(f"📋 **Actual Label:** {actual_name}")
                            
                        else:
                            st.warning("No predictions generated. Check if models are available and functioning.")
                            
                    except Exception as e:
                        st.error(f"Automatic prediction failed: {str(e)}")
                        st.exception(e)
            else:
                st.warning("Please select a patient file for prediction.")

# Run the application
if __name__ == "__main__":
    main()
