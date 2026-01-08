import sqlite3
from datetime import datetime
import os

class DatabaseSetup:
    def __init__(self, db_path="breast_cancer_app.db"):
        self.db_path = db_path
    
    def create_database(self):
        """Create database and all necessary tables."""
        print(f"Creating database: {self.db_path}")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create users table
        cursor.execute('''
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
        ''')
        
        # Create analysis_results table
        cursor.execute('''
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
        ''')
        
        # Create user_sessions table
        cursor.execute('''
        CREATE TABLE IF NOT EXISTS user_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            session_token TEXT UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            expires_at TIMESTAMP NOT NULL,
            is_active BOOLEAN DEFAULT 1,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
        ''')
        
        # Create fnirs_hex_files table (stores file content directly)
        cursor.execute('''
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
        ''')
        
        # Create fnirs_csv_files table (stores processed CSV content directly)
        cursor.execute('''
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
        ''')
        
        # Create fnirs_ml_results table
        cursor.execute('''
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
        ''')
        
        # Create best_models table
        cursor.execute('''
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
        ''')
        
        # Create patient_predictions table
        cursor.execute('''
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
        ''')
        
        # Create indexes for better performance
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_users_username ON users(username)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_analysis_user_id ON analysis_results(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_sessions_token ON user_sessions(session_token)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON user_sessions(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_fnirs_hex_user_id ON fnirs_hex_files(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_fnirs_csv_hex_id ON fnirs_csv_files(hex_file_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_fnirs_csv_user_id ON fnirs_csv_files(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_ml_results_user_id ON fnirs_ml_results(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_predictions_patient_id ON patient_predictions(patient_file_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_predictions_model_id ON patient_predictions(model_id)')
        
        conn.commit()
        conn.close()
        print("Database tables created successfully!")
        
    def create_test_users(self):
        """Create test users for development and testing."""
        print("Creating test users...")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        test_users = [
            {
                'username': 'testpatient',
                'email': 'patient@test.com',
                'password_hash': 'password123',
                'full_name': 'Test Patient',
                'user_type': 'patient'
            },
            {
                'username': 'testdoctor',
                'email': 'doctor@test.com',
                'password_hash': 'password123',
                'full_name': 'Dr. Test Doctor',
                'user_type': 'doctor'
            },
            {
                'username': 'researcher1',
                'email': 'researcher@test.com',
                'password_hash': 'password123',
                'full_name': 'Test Researcher',
                'user_type': 'researcher'
            },
            {
                'username': 'admin',
                'email': 'admin@test.com',
                'password_hash': 'admin123',
                'full_name': 'System Administrator',
                'user_type': 'admin'
            }
        ]
        
        for user_data in test_users:
            # Check if user already exists
            cursor.execute('SELECT id FROM users WHERE username = ?', (user_data['username'],))
            if cursor.fetchone():
                print(f"User {user_data['username']} already exists, skipping...")
                continue
            
            # Insert user with password hash
            cursor.execute('''
            INSERT INTO users (username, email, password_hash, full_name, user_type)
            VALUES (?, ?, ?, ?, ?)
            ''', (
                user_data['username'],
                user_data['email'],
                user_data['password_hash'],
                user_data['full_name'],
                user_data['user_type']
            ))
            
            print(f"Created user: {user_data['username']} ({user_data['user_type']})")
        
        conn.commit()
        conn.close()
        print("Test users created successfully!")
    
    def create_sample_analysis_results(self):
        """Create sample analysis results for testing."""
        print("Creating sample analysis results...")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get user IDs
        cursor.execute('SELECT id, username FROM users')
        users = cursor.fetchall()
        
        sample_results = [
            {
                'image_name': 'sample_mammogram_1.jpg',
                'detections_count': 1,
                'detections_data': '{"detections": [{"class": "Benign", "confidence": 0.85, "bbox": [100, 100, 200, 200]}]}',
                'risk_level': 'Low Risk',
                'has_malignant': False,
                'model_used': 'Best Model (best.pt)'
            },
            {
                'image_name': 'sample_mammogram_2.jpg',
                'detections_count': 1,
                'detections_data': '{"detections": [{"class": "Malignant", "confidence": 0.92, "bbox": [150, 150, 250, 250]}]}',
                'risk_level': 'High Risk',
                'has_malignant': True,
                'model_used': 'Best Model (best.pt)'
            },
            {
                'image_name': 'sample_mammogram_3.jpg',
                'detections_count': 2,
                'detections_data': '{"detections": [{"class": "Benign", "confidence": 0.78, "bbox": [120, 120, 180, 180]}, {"class": "Benign", "confidence": 0.82, "bbox": [200, 200, 260, 260]}]}',
                'risk_level': 'Low Risk',
                'has_malignant': False,
                'model_used': 'Best Model (best.pt)'
            }
        ]
        
        for user_id, username in users:
            if username != 'admin':  # Don't create analysis results for admin
                for i, result in enumerate(sample_results):
                    cursor.execute('''
                    INSERT INTO analysis_results 
                    (user_id, image_name, detections_count, detections_data, risk_level, has_malignant, model_used)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        user_id,
                        f"{username}_{result['image_name']}",
                        result['detections_count'],
                        result['detections_data'],
                        result['risk_level'],
                        result['has_malignant'],
                        result['model_used']
                    ))
                
                print(f"Created sample results for user: {username}")
        
        conn.commit()
        conn.close()
        print("Sample analysis results created successfully!")
    
    def create_sample_fnirs_data(self):
        """Create sample fNIRS data for testing."""
        print("Creating sample fNIRS data...")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get user IDs
        cursor.execute('SELECT id, username FROM users WHERE user_type != ?', ('admin',))
        users = cursor.fetchall()
        
        sample_hex_files = [
            {
                'filename': 'patient_1.hex',
                'file_content': '48656C6C6F20576F726C64',  # Sample hex content
                'file_size': 12,
                'patient_number': 1,
                'label': 0,
                'label_name': 'healthy'
            },
            {
                'filename': 'patient_55.hex',
                'file_content': '54657374204865782046696C65',  # Sample hex content
                'file_size': 15,
                'patient_number': 55,
                'label': 1,
                'label_name': 'cancer'
            },
            {
                'filename': 'patient_25.hex',
                'file_content': '416E6F746865722054657374',  # Sample hex content
                'file_size': 13,
                'patient_number': 25,
                'label': 0,
                'label_name': 'healthy'
            }
        ]
        
        sample_csv_content = '''Frame,Voltage_760nm,Voltage_850nm,OD_760nm,OD_850nm,HbO_Combined,HbR_Combined
1,2.5,2.3,0.1,0.08,0.5,-0.2
2,2.4,2.2,0.12,0.09,0.6,-0.25
3,2.6,2.4,0.09,0.07,0.45,-0.15'''
        
        for user_id, username in users:
            for hex_file in sample_hex_files:
                # Insert hex file
                cursor.execute('''
                INSERT INTO fnirs_hex_files 
                (user_id, filename, file_content, file_size, patient_number, label, label_name, processed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    user_id,
                    f"{username}_{hex_file['filename']}",
                    hex_file['file_content'],
                    hex_file['file_size'],
                    hex_file['patient_number'],
                    hex_file['label'],
                    hex_file['label_name'],
                    True  # Mark as processed
                ))
                
                hex_file_id = cursor.lastrowid
                
                # Insert corresponding CSV file
                cursor.execute('''
                INSERT INTO fnirs_csv_files 
                (hex_file_id, user_id, filename, file_content, file_size, processing_type, frames_count, baseline_frames)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    hex_file_id,
                    user_id,
                    f"{username}_{hex_file['filename'].replace('.hex', '_processed.csv')}",
                    sample_csv_content,
                    len(sample_csv_content),
                    'automated_dynamic',
                    3,
                    100
                ))
            
            print(f"Created sample fNIRS data for user: {username}")
        
        conn.commit()
        conn.close()
        print("Sample fNIRS data created successfully!")
    
    def create_sample_ml_results(self):
        """Create sample ML results for testing."""
        print("Creating sample ML results...")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get a researcher user ID
        cursor.execute('SELECT id FROM users WHERE user_type = ? LIMIT 1', ('researcher',))
        researcher_result = cursor.fetchone()
        
        if not researcher_result:
            print("No researcher user found, skipping ML results creation")
            return
        
        researcher_id = researcher_result[0]
        
        sample_ml_results = [
            {
                'dataset_name': 'sample_dataset_001',
                'model_name': 'Random Forest',
                'accuracy': 0.92,
                'precision_healthy': 0.90,
                'recall_healthy': 0.95,
                'precision_cancer': 0.94,
                'recall_cancer': 0.89,
                'training_samples': 70,
                'testing_samples': 30,
                'features_used': '["HbO_mean", "HbO_std", "HbR_mean", "HbR_std"]',
                'model_path': 'trained_models/random_forest_sample.joblib'
            },
            {
                'dataset_name': 'sample_dataset_001',
                'model_name': 'Logistic Regression',
                'accuracy': 0.88,
                'precision_healthy': 0.85,
                'recall_healthy': 0.92,
                'precision_cancer': 0.91,
                'recall_cancer': 0.84,
                'training_samples': 70,
                'testing_samples': 30,
                'features_used': '["HbO_mean", "HbO_std", "HbR_mean", "HbR_std"]',
                'model_path': 'trained_models/logistic_regression_sample.joblib'
            }
        ]
        
        for ml_result in sample_ml_results:
            cursor.execute('''
            INSERT INTO fnirs_ml_results 
            (user_id, dataset_name, model_name, accuracy, precision_healthy, recall_healthy, 
             precision_cancer, recall_cancer, training_samples, testing_samples, features_used, model_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                researcher_id,
                ml_result['dataset_name'],
                ml_result['model_name'],
                ml_result['accuracy'],
                ml_result['precision_healthy'],
                ml_result['recall_healthy'],
                ml_result['precision_cancer'],
                ml_result['recall_cancer'],
                ml_result['training_samples'],
                ml_result['testing_samples'],
                ml_result['features_used'],
                ml_result['model_path']
            ))
            
            ml_result_id = cursor.lastrowid
            
            # Add to best_models if it's the Random Forest (higher accuracy)
            if ml_result['model_name'] == 'Random Forest':
                cursor.execute('''
                INSERT OR REPLACE INTO best_models 
                (model_type, model_result_id, accuracy, model_path)
                VALUES (?, ?, ?, ?)
                ''', (
                    ml_result['model_name'],
                    ml_result_id,
                    ml_result['accuracy'],
                    ml_result['model_path']
                ))
        
        print("Created sample ML results")
        
        conn.commit()
        conn.close()
        print("Sample ML results created successfully!")
    
    def verify_database(self):
        """Verify database setup and show statistics."""
        print("\nDatabase Verification:")
        print("=" * 50)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check users table
        cursor.execute('SELECT COUNT(*) FROM users')
        user_count = cursor.fetchone()[0]
        print(f"Total users: {user_count}")
        
        # Show users by type
        cursor.execute('SELECT user_type, COUNT(*) FROM users GROUP BY user_type')
        user_types = cursor.fetchall()
        for user_type, count in user_types:
            print(f"   - {user_type}: {count}")
        
        # Check analysis results
        cursor.execute('SELECT COUNT(*) FROM analysis_results')
        analysis_count = cursor.fetchone()[0]
        print(f"Total analysis results: {analysis_count}")
        
        # Check sessions table
        cursor.execute('SELECT COUNT(*) FROM user_sessions')
        session_count = cursor.fetchone()[0]
        print(f"Total sessions: {session_count}")
        
        # Check fNIRS tables
        cursor.execute('SELECT COUNT(*) FROM fnirs_hex_files')
        hex_files_count = cursor.fetchone()[0]
        print(f"Total fNIRS hex files: {hex_files_count}")
        
        cursor.execute('SELECT COUNT(*) FROM fnirs_csv_files')
        csv_files_count = cursor.fetchone()[0]
        print(f"Total fNIRS CSV files: {csv_files_count}")
        
        cursor.execute('SELECT COUNT(*) FROM fnirs_ml_results')
        ml_results_count = cursor.fetchone()[0]
        print(f"Total ML results: {ml_results_count}")
        
        cursor.execute('SELECT COUNT(*) FROM best_models')
        best_models_count = cursor.fetchone()[0]
        print(f"Total best models: {best_models_count}")
        
        cursor.execute('SELECT COUNT(*) FROM patient_predictions')
        predictions_count = cursor.fetchone()[0]
        print(f"Total patient predictions: {predictions_count}")
        
        # Show recent users with passwords
        print("\nTest Users and Passwords:")
        cursor.execute('''
        SELECT username, password_hash, full_name, user_type, registration_date 
        FROM users 
        ORDER BY registration_date DESC 
        LIMIT 10
        ''')
        recent_users = cursor.fetchall()
        for username, password_hash, full_name, user_type, created_at in recent_users:
            print(f"   - {username} / {password_hash} ({full_name}) - {user_type}")
        
        conn.close()
        print("\nDatabase verification completed!")
    
    def reset_database(self):
        """Reset database by dropping all tables and recreating them."""
        print("Resetting database...")
        
        if os.path.exists(self.db_path):
            os.remove(self.db_path)
            print(f"Removed existing database: {self.db_path}")
        
        self.create_database()
        self.create_test_users()
        self.create_sample_analysis_results()
        self.create_sample_fnirs_data()
        self.create_sample_ml_results()
        print("Database reset completed!")

def main():
    """Main setup function with interactive menu."""
    print("Breast Cancer Detection App - Database Setup")
    print("=" * 60)
    
    db_setup = DatabaseSetup()
    
    while True:
        print("\nChoose an option:")
        print("1. Create new database (if not exists)")
        print("2. Reset database (delete and recreate)")
        print("3. Create test users only")
        print("4. Verify database")
        print("5. Add sample analysis results")
        print("6. Add sample fNIRS data")
        print("7. Add sample ML results")
        print("8. Exit")
        
        choice = input("\nEnter your choice (1-8): ").strip()
        
        if choice == '1':
            if os.path.exists(db_setup.db_path):
                print(f"Database {db_setup.db_path} already exists!")
                overwrite = input("Do you want to continue anyway? (y/n): ").strip().lower()
                if overwrite != 'y':
                    continue
            
            db_setup.create_database()
            db_setup.create_test_users()
            db_setup.create_sample_analysis_results()
            db_setup.create_sample_fnirs_data()
            db_setup.create_sample_ml_results()
            db_setup.verify_database()
            
        elif choice == '2':
            confirm = input("This will delete all existing data. Continue? (y/n): ").strip().lower()
            if confirm == 'y':
                db_setup.reset_database()
                db_setup.verify_database()
            
        elif choice == '3':
            db_setup.create_test_users()
            
        elif choice == '4':
            if not os.path.exists(db_setup.db_path):
                print(f"Database {db_setup.db_path} does not exist!")
                print("Please create the database first (option 1)")
                continue
            db_setup.verify_database()
            
        elif choice == '5':
            if not os.path.exists(db_setup.db_path):
                print(f"Database {db_setup.db_path} does not exist!")
                continue
            db_setup.create_sample_analysis_results()
            
        elif choice == '6':
            if not os.path.exists(db_setup.db_path):
                print(f"Database {db_setup.db_path} does not exist!")
                continue
            db_setup.create_sample_fnirs_data()
            
        elif choice == '7':
            if not os.path.exists(db_setup.db_path):
                print(f"Database {db_setup.db_path} does not exist!")
                continue
            db_setup.create_sample_ml_results()
            
        elif choice == '8':
            print("Goodbye!")
            break
            
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()