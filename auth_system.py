"""
User Authentication and Database Management for Breast Cancer Detection App
"""

import sqlite3
import datetime
import json
import os
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

def convert_numpy_types(obj):
    """Convert NumPy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_types(item) for item in obj]
    elif hasattr(obj, 'item'):  # Handle numpy scalar types
        return obj.item()
    return obj

class UserDatabase:
    """Database manager for user authentication and analysis results"""
    
    def __init__(self, db_path="breast_cancer_app.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize the database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT,
                registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                user_type TEXT DEFAULT 'patient',
                is_active BOOLEAN DEFAULT 1
            )
        """)
        
        # Analysis results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analysis_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                analysis_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                image_name TEXT NOT NULL,
                image_path TEXT,
                model_used TEXT,
                confidence_threshold REAL,
                iou_threshold REAL,
                detections_count INTEGER,
                detections_data TEXT,
                risk_level TEXT,
                has_malignant BOOLEAN,
                notes TEXT,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        
        # User sessions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                session_token TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP NOT NULL,
                is_active BOOLEAN DEFAULT 1,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        
        # FNIRS hex files table - modified to store content directly
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fnirs_hex_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_content TEXT NOT NULL,
                file_size INTEGER,
                patient_number INTEGER,
                label INTEGER,
                label_name TEXT,
                upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                processed BOOLEAN DEFAULT 0,
                notes TEXT,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        
        # FNIRS processed CSV files table - modified to store content directly
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fnirs_csv_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hex_file_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_content TEXT NOT NULL,
                file_size INTEGER,
                processing_type TEXT,
                frames_count INTEGER,
                baseline_frames INTEGER,
                features_extracted BOOLEAN DEFAULT 0,
                processing_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                notes TEXT,
                FOREIGN KEY (hex_file_id) REFERENCES fnirs_hex_files (id),
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        
        # FNIRS ML results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fnirs_ml_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                dataset_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                accuracy REAL,
                precision_healthy REAL,
                recall_healthy REAL,
                precision_cancer REAL,
                recall_cancer REAL,
                training_samples INTEGER,
                testing_samples INTEGER,
                features_used TEXT,
                model_path TEXT,
                training_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                notes TEXT,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        
        # Best models tracking table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS best_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_type TEXT NOT NULL UNIQUE,
                model_result_id INTEGER NOT NULL,
                accuracy REAL NOT NULL,
                model_path TEXT NOT NULL,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                notes TEXT,
                FOREIGN KEY (model_result_id) REFERENCES fnirs_ml_results (id)
            )
        """)
        
        # Patient predictions table for automatic predictions
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS patient_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_file_id INTEGER NOT NULL,
                model_id INTEGER NOT NULL,
                predicted_label INTEGER NOT NULL,
                confidence REAL NOT NULL,
                actual_label INTEGER,
                is_correct BOOLEAN,
                prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_file_id) REFERENCES fnirs_hex_files (id),
                FOREIGN KEY (model_id) REFERENCES best_models (id)
            )
        """)
        
        conn.commit()
        conn.close()
    
    def hash_password(self, password):
        """Store password as plain text (no encryption)"""
        return password
    
    def create_user(self, username, email, password, full_name="", user_type="patient"):
        """Create a new user account"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            password_hash = self.hash_password(password)
            cursor.execute("""
                INSERT INTO users (username, email, password_hash, full_name, user_type)
                VALUES (?, ?, ?, ?, ?)
            """, (username, email, password_hash, full_name, user_type))
            
            user_id = cursor.lastrowid
            conn.commit()
            return True, user_id
        except sqlite3.IntegrityError as e:
            if "username" in str(e):
                return False, "Username already exists"
            elif "email" in str(e):
                return False, "Email already exists"
            else:
                return False, "Registration failed"
        finally:
            conn.close()
    
    def authenticate_user(self, username, password):
        """Authenticate user login"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        password_hash = self.hash_password(password)
        cursor.execute("""
            SELECT id, username, email, full_name, user_type 
            FROM users 
            WHERE username = ? AND password_hash = ? AND is_active = 1
        """, (username, password_hash))
        
        user = cursor.fetchone()
        
        if user:
            # Update last login
            cursor.execute("""
                UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?
            """, (user[0],))
            conn.commit()
            
            return True, {
                'id': user[0],
                'username': user[1],
                'email': user[2],
                'full_name': user[3],
                'user_type': user[4]
            }
        
        conn.close()
        return False, None
    
    def save_analysis_result(self, user_id, image_name, detections, model_info):
        """Save analysis result to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Calculate risk assessment
        has_malignant = any(d.get('malignant', False) for d in detections)
        risk_level = "High" if has_malignant else "Low" if detections else "Normal"
        
        # Convert numpy types to JSON-serializable types
        detections_safe = convert_numpy_types(detections)
        
        cursor.execute("""
            INSERT INTO analysis_results (
                user_id, image_name, model_used, confidence_threshold, 
                iou_threshold, detections_count, detections_data, 
                risk_level, has_malignant
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            image_name,
            model_info.get('model_name', 'Unknown'),
            model_info.get('confidence_threshold', 0.25),
            model_info.get('iou_threshold', 0.45),
            len(detections),
            json.dumps(detections_safe),
            risk_level,
            has_malignant
        ))
        
        analysis_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return analysis_id
    
    def get_user_analysis_history(self, user_id, limit=50):
        """Get user's analysis history"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, analysis_date, image_name, detections_count, 
                   risk_level, has_malignant, model_used
            FROM analysis_results 
            WHERE user_id = ? 
            ORDER BY analysis_date DESC 
            LIMIT ?
        """, (user_id, limit))
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'id': r[0],
                'date': r[1],
                'image_name': r[2],
                'detections_count': r[3],
                'risk_level': r[4],
                'has_malignant': bool(r[5]),
                'model_used': r[6]
            }
            for r in results
        ]
    
    def get_analysis_details(self, analysis_id, user_id):
        """Get detailed analysis results"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT * FROM analysis_results 
            WHERE id = ? AND user_id = ?
        """, (analysis_id, user_id))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                'id': result[0],
                'user_id': result[1],
                'analysis_date': result[2],
                'image_name': result[3],
                'image_path': result[4],
                'model_used': result[5],
                'confidence_threshold': result[6],
                'iou_threshold': result[7],
                'detections_count': result[8],
                'detections_data': json.loads(result[9]) if result[9] else [],
                'risk_level': result[10],
                'has_malignant': bool(result[11]),
                'notes': result[12]
            }
        return None
    
    def get_user_statistics(self, user_id):
        """Get user statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get analysis count
        cursor.execute("SELECT COUNT(*) FROM analysis_results WHERE user_id = ?", (user_id,))
        analysis_count = cursor.fetchone()[0]
        
        # Get high risk detections count
        cursor.execute("SELECT COUNT(*) FROM analysis_results WHERE user_id = ? AND has_malignant = 1", (user_id,))
        high_risk_count = cursor.fetchone()[0]
        
        # Get recent activity (last 30 days)
        cursor.execute("""
            SELECT COUNT(*) FROM analysis_results 
            WHERE user_id = ? AND analysis_date > datetime('now', '-30 days')
        """, (user_id,))
        recent_activity = cursor.fetchone()[0]
        
        # Get FNIRS file count
        cursor.execute("SELECT COUNT(*) FROM fnirs_hex_files WHERE user_id = ?", (user_id,))
        fnirs_files_count = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'total_analyses': analysis_count,
            'high_risk_detections': high_risk_count,
            'recent_activity': recent_activity,
            'fnirs_files': fnirs_files_count
        }
    
    # FNIRS Database Methods
    def save_fnirs_hex_file(self, user_id, filename, file_content, file_size, patient_number=None):
        """Save FNIRS hex file content directly to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Infer label from patient number if provided
        label = None
        label_name = None
        if patient_number is not None:
            label = 0 if patient_number <= 50 else 1
            label_name = 'healthy' if label == 0 else 'cancer'
        
        cursor.execute("""
            INSERT INTO fnirs_hex_files (
                user_id, filename, file_content, file_size, patient_number, 
                label, label_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, filename, file_content, file_size, patient_number, label, label_name))
        
        hex_file_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return hex_file_id
    
    def save_fnirs_csv_file(self, hex_file_id, user_id, filename, csv_content, file_size, 
                           processing_type, frames_count=None, baseline_frames=None):
        """Save FNIRS processed CSV content directly to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO fnirs_csv_files (
                hex_file_id, user_id, filename, file_content, file_size,
                processing_type, frames_count, baseline_frames
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (hex_file_id, user_id, filename, csv_content, file_size, 
              processing_type, frames_count, baseline_frames))
        
        csv_file_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return csv_file_id

    def get_hex_file_content(self, hex_file_id):
        """Get hex file content from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT file_content FROM fnirs_hex_files WHERE id = ?', (hex_file_id,))
        result = cursor.fetchone()
        conn.close()
        return result[0] if result else None

    def get_csv_file_content(self, csv_file_id):
        """Get CSV file content from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT file_content FROM fnirs_csv_files WHERE id = ?', (csv_file_id,))
        result = cursor.fetchone()
        conn.close()
        return result[0] if result else None

    def save_fnirs_ml_results(self, user_id, dataset_name, model_name, results_dict):
        """Save FNIRS ML training results to database and update best models if applicable"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO fnirs_ml_results (
                user_id, dataset_name, model_name, accuracy,
                precision_healthy, recall_healthy, precision_cancer, recall_cancer,
                training_samples, testing_samples, features_used, model_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id, dataset_name, model_name, results_dict.get('accuracy'),
            results_dict.get('precision_healthy'), results_dict.get('recall_healthy'),
            results_dict.get('precision_cancer'), results_dict.get('recall_cancer'),
            results_dict.get('training_samples'), results_dict.get('testing_samples'),
            json.dumps(results_dict.get('features_used', [])),
            results_dict.get('model_path')
        ))

        ml_result_id = cursor.lastrowid
        conn.commit()
        conn.close()

        # Check if this should be the new best model for its type
        accuracy = results_dict.get('accuracy')
        model_path = results_dict.get('model_path')
        if accuracy and model_path:
            self.update_best_model(model_name, ml_result_id, accuracy, model_path)

        return ml_result_id
    
    def get_user_fnirs_files(self, user_id, limit=None):
        """Get user's FNIRS hex files"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if limit is not None:
            cursor.execute("""
                SELECT id, filename, patient_number, label_name, upload_date, processed
                FROM fnirs_hex_files 
                WHERE user_id = ? 
                ORDER BY upload_date DESC 
                LIMIT ?
            """, (user_id, limit))
        else:
            cursor.execute("""
                SELECT id, filename, patient_number, label_name, upload_date, processed
                FROM fnirs_hex_files 
                WHERE user_id = ? 
                ORDER BY upload_date DESC
            """, (user_id,))
        
        files = cursor.fetchall()
        conn.close()
        
        return [
            {
                'id': f[0], 'filename': f[1], 'patient_number': f[2],
                'label': f[3], 'upload_date': f[4], 'processed': bool(f[5])
            }
            for f in files
        ]
    
    def get_user_fnirs_ml_results(self, user_id, limit=20):
        """Get user's FNIRS ML results"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT model_name, accuracy, precision_healthy, recall_healthy,
                   precision_cancer, recall_cancer, training_date, model_path
            FROM fnirs_ml_results 
            WHERE user_id = ? 
            ORDER BY training_date DESC 
            LIMIT ?
        """, (user_id, limit))
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'model': r[0], 'accuracy': r[1], 'precision_healthy': r[2],
                'recall_healthy': r[3], 'precision_cancer': r[4], 
                'recall_cancer': r[5], 'date': r[6], 'model_path': r[7]
            }
            for r in results
        ]
    
    def update_fnirs_hex_file_processed(self, hex_file_id, processed=True):
        """Update the processed status of a hex file"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE fnirs_hex_files 
            SET processed = ? 
            WHERE id = ?
        """, (1 if processed else 0, hex_file_id))
        
        conn.commit()
        conn.close()
        
        return cursor.rowcount > 0
    
    # Best Models Management Methods
    def update_best_model(self, model_type, model_result_id, accuracy, model_path):
        """Update or insert the best model for a given model type"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Check if there's already a best model for this type
            cursor.execute("SELECT id, accuracy FROM best_models WHERE model_type = ?", (model_type,))
            existing = cursor.fetchone()
            
            if existing:
                existing_id, existing_accuracy = existing
                # Update only if new model is better
                if accuracy > existing_accuracy:
                    cursor.execute("""
                        UPDATE best_models 
                        SET model_result_id = ?, accuracy = ?, model_path = ?, last_updated = CURRENT_TIMESTAMP
                        WHERE model_type = ?
                    """, (model_result_id, accuracy, model_path, model_type))
                    updated = True
                else:
                    updated = False
            else:
                # Insert new best model
                cursor.execute("""
                    INSERT INTO best_models (model_type, model_result_id, accuracy, model_path)
                    VALUES (?, ?, ?, ?)
                """, (model_type, model_result_id, accuracy, model_path))
                updated = True
            
            conn.commit()
            return updated
        except Exception as e:
            conn.rollback()
            return False
        finally:
            conn.close()
    
    def get_best_models(self):
        """Get all current best models"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT bm.id, bm.model_type, bm.accuracy, bm.model_path, bm.last_updated,
                   mr.model_name, mr.training_date, mr.user_id, u.username
            FROM best_models bm
            JOIN fnirs_ml_results mr ON bm.model_result_id = mr.id
            JOIN users u ON mr.user_id = u.id
            ORDER BY bm.accuracy DESC
        """)
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'id': r[0], 'model_type': r[1], 'accuracy': r[2], 'model_path': r[3],
                'last_updated': r[4], 'model_name': r[5], 'training_date': r[6],
                'user_id': r[7], 'username': r[8]
            }
            for r in results
        ]
    
    def get_best_model_by_type(self, model_type):
        """Get the best model for a specific model type"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT bm.id, bm.model_type, bm.accuracy, bm.model_path, bm.last_updated,
                   mr.model_name, mr.training_date, mr.features_used
            FROM best_models bm
            JOIN fnirs_ml_results mr ON bm.model_result_id = mr.id
            WHERE bm.model_type = ?
        """, (model_type,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                'id': result[0], 'model_type': result[1], 'accuracy': result[2], 
                'model_path': result[3], 'last_updated': result[4], 'model_name': result[5],
                'training_date': result[6], 'features_used': result[7]
            }
        return None
    
    def save_patient_prediction(self, patient_file_id, model_id, predicted_label, confidence, actual_label=None):
        """Save a patient prediction result"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        is_correct = None
        if actual_label is not None:
            is_correct = predicted_label == actual_label
        
        cursor.execute("""
            INSERT INTO patient_predictions 
            (patient_file_id, model_id, predicted_label, confidence, actual_label, is_correct)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (patient_file_id, model_id, predicted_label, confidence, actual_label, is_correct))
        
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return prediction_id
    
    def get_patient_predictions(self, patient_file_id=None, limit=50):
        """Get patient predictions with optional filtering"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if patient_file_id:
            cursor.execute("""
                SELECT pp.id, pp.patient_file_id, pp.predicted_label, pp.confidence, 
                       pp.actual_label, pp.is_correct, pp.prediction_date,
                       bm.model_type, h.filename, h.patient_number
                FROM patient_predictions pp
                JOIN best_models bm ON pp.model_id = bm.id
                JOIN fnirs_hex_files h ON pp.patient_file_id = h.id
                WHERE pp.patient_file_id = ?
                ORDER BY pp.prediction_date DESC
                LIMIT ?
            """, (patient_file_id, limit))
        else:
            cursor.execute("""
                SELECT pp.id, pp.patient_file_id, pp.predicted_label, pp.confidence, 
                       pp.actual_label, pp.is_correct, pp.prediction_date,
                       bm.model_type, h.filename, h.patient_number
                FROM patient_predictions pp
                JOIN best_models bm ON pp.model_id = bm.id
                JOIN fnirs_hex_files h ON pp.patient_file_id = h.id
                ORDER BY pp.prediction_date DESC
                LIMIT ?
            """, (limit,))
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'id': r[0], 'patient_file_id': r[1], 'predicted_label': r[2], 'confidence': r[3],
                'actual_label': r[4], 'is_correct': r[5], 'prediction_date': r[6],
                'model_type': r[7], 'filename': r[8], 'patient_number': r[9]
            }
            for r in results
        ]

    def delete_ml_result(self, ml_result_id):
        """Delete an ML result"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute("DELETE FROM fnirs_ml_results WHERE id = ?", (ml_result_id,))
            conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            conn.rollback()
            return False
        finally:
            conn.close()
    
    def delete_analysis_result(self, analysis_id):
        """Delete an analysis result"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute("DELETE FROM analysis_results WHERE id = ?", (analysis_id,))
            conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            conn.rollback()
            return False
        finally:
            conn.close()

    def delete_fnirs_hex_file(self, hex_file_id):
        """Delete a fNIRS hex file and its associated CSV files"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # First delete associated CSV files
            cursor.execute("DELETE FROM fnirs_csv_files WHERE hex_file_id = ?", (hex_file_id,))
            
            # Then delete the hex file record
            cursor.execute("DELETE FROM fnirs_hex_files WHERE id = ?", (hex_file_id,))
            
            conn.commit()
            return cursor.rowcount > 0
        except Exception as e:
            conn.rollback()
            return False
        finally:
            conn.close()
    
    def delete_multiple_fnirs_hex_files(self, hex_file_ids):
        """Delete multiple fNIRS hex files and their associated CSV files"""
        if not hex_file_ids:
            return 0
            
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            deleted_count = 0
            for hex_file_id in hex_file_ids:
                # First delete associated CSV files
                cursor.execute("DELETE FROM fnirs_csv_files WHERE hex_file_id = ?", (hex_file_id,))
                
                # Then delete the hex file record
                cursor.execute("DELETE FROM fnirs_hex_files WHERE id = ?", (hex_file_id,))
                
                if cursor.rowcount > 0:
                    deleted_count += 1
            
            conn.commit()
            return deleted_count
        except Exception as e:
            conn.rollback()
            return 0
        finally:
            conn.close()
    
    def get_multiple_csv_files_content(self, hex_file_ids):
        """Get CSV content for multiple hex files for bulk download"""
        if not hex_file_ids:
            return []
            
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Build query with placeholders for multiple IDs
        placeholders = ','.join(['?' for _ in hex_file_ids])
        
        cursor.execute(f"""
            SELECT h.filename, c.file_content, c.filename as csv_filename
            FROM fnirs_hex_files h
            JOIN fnirs_csv_files c ON h.id = c.hex_file_id
            WHERE h.id IN ({placeholders})
            ORDER BY h.filename
        """, hex_file_ids)
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'hex_filename': r[0],
                'csv_content': r[1], 
                'csv_filename': r[2]
            }
            for r in results
        ]
    
    def get_database_statistics(self):
        """Get comprehensive database statistics for doctors/researchers"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        stats = {}
        
        # User statistics
        cursor.execute("SELECT user_type, COUNT(*) FROM users GROUP BY user_type")
        user_stats = dict(cursor.fetchall())
        stats['users'] = user_stats
        
        # FNIRS files statistics
        cursor.execute("SELECT COUNT(*) FROM fnirs_hex_files")
        stats['total_fnirs_files'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM fnirs_hex_files WHERE processed = 1")
        stats['processed_fnirs_files'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT label_name, COUNT(*) FROM fnirs_hex_files WHERE label_name IS NOT NULL GROUP BY label_name")
        label_stats = dict(cursor.fetchall())
        stats['fnirs_labels'] = label_stats
        
        # Analysis results statistics
        cursor.execute("SELECT COUNT(*) FROM analysis_results")
        stats['total_analyses'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT risk_level, COUNT(*) FROM analysis_results GROUP BY risk_level")
        risk_stats = dict(cursor.fetchall())
        stats['risk_levels'] = risk_stats
        
        # ML results statistics
        cursor.execute("SELECT COUNT(*) FROM fnirs_ml_results")
        stats['total_ml_results'] = cursor.fetchone()[0]
        
        cursor.execute("SELECT model_name, COUNT(*) FROM fnirs_ml_results GROUP BY model_name")
        model_stats = dict(cursor.fetchall())
        stats['ml_models'] = model_stats
        
        conn.close()
        return stats
    
    # Missing Database Methods Implementation
    def get_all_ml_results(self, limit=100):
        """Get all ML results from all users"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT ml.id, ml.dataset_name, ml.model_name, ml.accuracy,
                   ml.precision_healthy, ml.recall_healthy, ml.precision_cancer, ml.recall_cancer,
                   ml.training_samples, ml.testing_samples, ml.features_used, ml.model_path,
                   ml.training_date, u.username, u.user_type
            FROM fnirs_ml_results ml
            JOIN users u ON ml.user_id = u.id
            ORDER BY ml.training_date DESC
            LIMIT ?
        """, (limit,))
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'id': r[0], 'dataset_name': r[1], 'model': r[2], 'accuracy': r[3],
                'precision_healthy': r[4], 'recall_healthy': r[5], 
                'precision_cancer': r[6], 'recall_cancer': r[7],
                'training_samples': r[8], 'testing_samples': r[9],
                'features_used': json.loads(r[10]) if r[10] else [],
                'model_path': r[11], 'date': r[12], 'username': r[13], 'user_type': r[14]
            }
            for r in results
        ]
    
    def get_fnirs_csv_files_by_hex_id(self, hex_file_id):
        """Get CSV files associated with a specific hex file - includes content"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, filename, file_content, file_size, processing_type,
                   frames_count, baseline_frames, features_extracted, processing_date
            FROM fnirs_csv_files
            WHERE hex_file_id = ?
            ORDER BY processing_date DESC
        """, (hex_file_id,))
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'id': r[0], 'filename': r[1], 'file_content': r[2], 'file_size': r[3],
                'processing_type': r[4], 'frames_count': r[5], 'baseline_frames': r[6],
                'features_extracted': bool(r[7]), 'processing_date': r[8]
            }
            for r in results
        ]
    
    def get_all_fnirs_files(self, limit=100):
        """Get all fNIRS files from all users"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT h.id, h.filename, h.file_size, h.patient_number, h.label,
                   h.label_name, h.upload_date, h.processed, u.username, u.user_type
            FROM fnirs_hex_files h
            JOIN users u ON h.user_id = u.id
            ORDER BY h.upload_date DESC
            LIMIT ?
        """, (limit,))
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'id': r[0], 'filename': r[1], 'file_size': r[2], 'patient_number': r[3],
                'label': r[4], 'label_name': r[5], 'upload_date': r[6], 
                'processed': bool(r[7]), 'username': r[8], 'user_type': r[9]
            }
            for r in results
        ]
    
    def get_all_analysis_results(self, limit=100):
        """Get all analysis results from all users"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT ar.id, ar.analysis_date, ar.image_name, ar.detections_count,
                   ar.risk_level, ar.has_malignant, ar.model_used, ar.user_id,
                   u.username, u.user_type
            FROM analysis_results ar
            JOIN users u ON ar.user_id = u.id
            ORDER BY ar.analysis_date DESC
            LIMIT ?
        """, (limit,))
        
        results = cursor.fetchall()
        conn.close()
        
        return [
            {
                'id': r[0], 'date': r[1], 'image_name': r[2], 'detections_count': r[3],
                'risk_level': r[4], 'has_malignant': bool(r[5]), 'model_used': r[6],
                'user_id': r[7], 'username': r[8], 'user_type': r[9]
            }
            for r in results
        ]

    def migrate_files_to_database(self):
        """Migrate existing hex and CSV files from filesystem to database storage"""
        import os
        
        # Migrate hex files
        hex_dir = "uploads/hex"
        if os.path.exists(hex_dir):
            print(f"Migrating hex files from {hex_dir}...")
            for filename in os.listdir(hex_dir):
                if filename.endswith('.hex'):
                    file_path = os.path.join(hex_dir, filename)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                        
                        # Extract patient number
                        patient_number = None
                        try:
                            patient_number = int(filename.replace('patient_', '').replace('.hex', ''))
                        except:
                            pass
                        
                        # Save to database (using a default user_id of 1 for admin)
                        # In production, you'd want to map files to correct users
                        hex_file_id = self.save_fnirs_hex_file(
                            user_id=1,  # Default to admin user
                            filename=filename,
                            file_content=content,
                            file_size=len(content),
                            patient_number=patient_number
                        )
                        print(f"Migrated hex file: {filename} -> ID {hex_file_id}")
                        
                    except Exception as e:
                        print(f"Error migrating {filename}: {str(e)}")
        
        # Migrate CSV files
        csv_dir = "uploads/csv"
        if os.path.exists(csv_dir):
            print(f"Migrating CSV files from {csv_dir}...")
            for filename in os.listdir(csv_dir):
                if filename.endswith('.csv'):
                    file_path = os.path.join(csv_dir, filename)
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                        
                        # Try to find corresponding hex file
                        hex_filename = filename.replace('_processed.csv', '.hex')
                        hex_file_id = self.find_hex_file_by_name(hex_filename)
                        
                        if hex_file_id:
                            # Count frames in CSV
                            frames_count = len(content.split('\n')) - 1  # Subtract header
                            
                            csv_file_id = self.save_fnirs_csv_file(
                                hex_file_id=hex_file_id,
                                user_id=1,  # Default to admin user
                                filename=filename,
                                csv_content=content,
                                file_size=len(content.encode('utf-8')),
                                processing_type='migrated',
                                frames_count=frames_count
                            )
                            print(f"Migrated CSV file: {filename} -> ID {csv_file_id}")
                        else:
                            print(f"No corresponding hex file found for {filename}")
                            
                    except Exception as e:
                        print(f"Error migrating {filename}: {str(e)}")
        
        print("Migration completed!")
    
    def find_hex_file_by_name(self, filename):
        """Find hex file ID by filename"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT id FROM fnirs_hex_files WHERE filename = ?', (filename,))
        result = cursor.fetchone()
        conn.close()
        return result[0] if result else None
    
class SessionManager:
    """Session management for user authentication"""
    
    def __init__(self):
        # Initialize session state if not exists
        if 'user_authenticated' not in st.session_state:
            st.session_state.user_authenticated = False
        if 'current_user' not in st.session_state:
            st.session_state.current_user = None
    
    def login_user(self, user_data):
        """Login user and set session state"""
        st.session_state.user_authenticated = True
        st.session_state.current_user = user_data
    
    def logout_user(self):
        """Logout user and clear session state"""
        st.session_state.user_authenticated = False
        st.session_state.current_user = None
    
    def is_authenticated(self):
        """Check if user is authenticated"""
        return st.session_state.get('user_authenticated', False)
    
    def get_current_user(self):
        """Get current user data"""
        return st.session_state.get('current_user')

def get_database():
    """Get user database instance"""
    return UserDatabase()

def get_auth_manager():
    """Get authentication manager instance"""
    return SessionManager()

def create_user_dashboard(auth_manager, db_manager):
    """Create user dashboard interface showing user statistics and history"""
    current_user = auth_manager.get_current_user()
    
    if not current_user:
        st.error("User not authenticated")
        return
    
    st.markdown('<h2 class="sub-header">📊 User Dashboard</h2>', unsafe_allow_html=True)
    
    # Get user statistics
    user_stats = db_manager.get_user_statistics(current_user['id'])
    
    # Display overview metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Analyses", user_stats['total_analyses'])
    
    with col2:
        st.metric("High Risk Detections", user_stats['high_risk_detections'])
    
    with col3:
        st.metric("Recent Activity (30 days)", user_stats['recent_activity'])
    
    with col4:
        st.metric("fNIRS Files", user_stats['fnirs_files'])
    
    # Create tabs for different dashboard sections
    tab1, tab2, tab3 = st.tabs(["📈 Analysis History", "🧠 fNIRS Data", "📊 Statistics"])
    
    with tab1:
        st.markdown("### Recent Analysis Results")
        
        # Get user's analysis history
        analysis_history = db_manager.get_user_analysis_history(current_user['id'], limit=20)
        
        if analysis_history:
            # Convert to DataFrame for display
            df = pd.DataFrame(analysis_history)
            df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d %H:%M')
            
            # Display table
            st.dataframe(
                df[['date', 'image_name', 'detections_count', 'risk_level', 'has_malignant', 'model_used']],
                column_config={
                    'date': 'Analysis Date',
                    'image_name': 'Image Name',
                    'detections_count': 'Detections',
                    'risk_level': 'Risk Level',
                    'has_malignant': 'Malignant Found',
                    'model_used': 'Model Used'
                },
                use_container_width=True
            )
            
            # Risk level distribution chart
            if len(analysis_history) > 1:
                risk_counts = df['risk_level'].value_counts()
                fig = px.pie(values=risk_counts.values, names=risk_counts.index, 
                           title="Risk Level Distribution")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No analysis results found. Start by uploading and analyzing some images!")
    
    with tab2:
        st.markdown("### fNIRS Data Overview")
        
        # Get user's fNIRS files
        fnirs_files = db_manager.get_user_fnirs_files(current_user['id'])
        
        if fnirs_files:
            # Convert to DataFrame
            fnirs_df = pd.DataFrame(fnirs_files)
            fnirs_df['upload_date'] = pd.to_datetime(fnirs_df['upload_date']).dt.strftime('%Y-%m-%d %H:%M')
            
            # Display files table
            st.dataframe(
                fnirs_df[['filename', 'patient_number', 'label', 'upload_date', 'processed']],
                column_config={
                    'filename': 'File Name',
                    'patient_number': 'Patient #',
                    'label': 'Label',
                    'upload_date': 'Upload Date',
                    'processed': 'Processed'
                },
                use_container_width=True
            )
            
            # Processing status chart
            processed_counts = fnirs_df['processed'].value_counts()
            fig = px.bar(x=['Processed', 'Unprocessed'], y=[processed_counts.get(True, 0), processed_counts.get(False, 0)],
                        title="fNIRS Files Processing Status")
            st.plotly_chart(fig, use_container_width=True)
            
            # Label distribution if available
            if 'label' in fnirs_df.columns and fnirs_df['label'].notna().any():
                label_counts = fnirs_df['label'].value_counts()
                fig = px.pie(values=label_counts.values, names=label_counts.index,
                           title="fNIRS Data Label Distribution")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No fNIRS files uploaded yet. Use the 'fNIRS Processing' tab to upload data!")
        
        # Get user's ML results
        ml_results = db_manager.get_user_fnirs_ml_results(current_user['id'])
        
        if ml_results:
            st.markdown("### ML Training Results")
            ml_df = pd.DataFrame(ml_results)
            ml_df['date'] = pd.to_datetime(ml_df['date']).dt.strftime('%Y-%m-%d %H:%M')
            
            st.dataframe(
                ml_df[['model', 'accuracy', 'precision_healthy', 'recall_healthy', 
                      'precision_cancer', 'recall_cancer', 'date']],
                column_config={
                    'model': 'Model',
                    'accuracy': st.column_config.NumberColumn('Accuracy', format="%.3f"),
                    'precision_healthy': st.column_config.NumberColumn('Precision (Healthy)', format="%.3f"),
                    'recall_healthy': st.column_config.NumberColumn('Recall (Healthy)', format="%.3f"),
                    'precision_cancer': st.column_config.NumberColumn('Precision (Cancer)', format="%.3f"),
                    'recall_cancer': st.column_config.NumberColumn('Recall (Cancer)', format="%.3f"),
                    'date': 'Training Date'
                },
                use_container_width=True
            )
    
    with tab3:
        st.markdown("### Personal Statistics")
        
        # User profile information
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Profile Information")
            st.write(f"**Username:** {current_user['username']}")
            st.write(f"**Full Name:** {current_user.get('full_name', 'Not provided')}")
            st.write(f"**Email:** {current_user['email']}")
            st.write(f"**User Type:** {current_user['user_type'].title()}")
        
        with col2:
            st.markdown("#### Activity Summary")
            st.write(f"**Total Analyses:** {user_stats['total_analyses']}")
            st.write(f"**High Risk Found:** {user_stats['high_risk_detections']}")
            st.write(f"**fNIRS Files:** {user_stats['fnirs_files']}")
            st.write(f"**Recent Activity:** {user_stats['recent_activity']} (last 30 days)")
        
        # Activity timeline if there's enough data
        if user_stats['total_analyses'] > 0:
            st.markdown("#### Recent Activity Timeline")
            analysis_history = db_manager.get_user_analysis_history(current_user['id'], limit=50)
            
            if len(analysis_history) > 1:
                df = pd.DataFrame(analysis_history)
                df['date'] = pd.to_datetime(df['date'])
                df['day'] = df['date'].dt.date
                
                # Group by day and count
                daily_counts = df.groupby('day').size().reset_index(name='count')
                daily_counts['day'] = pd.to_datetime(daily_counts['day'])
                
                fig = px.line(daily_counts, x='day', y='count', 
                            title="Daily Analysis Activity",
                            labels={'day': 'Date', 'count': 'Number of Analyses'})
                st.plotly_chart(fig, use_container_width=True)
