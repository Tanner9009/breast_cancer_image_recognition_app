"""
Breast Cancer YOLO Model Training - Clean Version
This script trains YOLO models on the prepared breast cancer dataset 
for detecting abnormalities (masses and calcifications).
"""

import os
import torch
import json
import subprocess
from pathlib import Path
import logging
import yaml

# Set environment variables for AMD GPU support
os.environ['HIP_VISIBLE_DEVICES'] = '0'
os.environ['HSA_OVERRIDE_GFX_VERSION'] = '11.0.0'
os.environ['HCC_AMDGPU_TARGET'] = 'gfx1101'  # Fixed for RX 7800XT
os.environ['PYTORCH_HIP_ALLOC_CONF'] = 'expandable_segments:False'
os.environ['HIP_LAUNCH_BLOCKING'] = '1'

# Fix PyTorch memory allocator issues
try:
    torch.cuda.empty_cache()
    # Disable expandable segments which can cause issues with ROCm
    if hasattr(torch.cuda, 'memory'):
        torch.cuda.memory._set_allocator_settings("expandable_segments:False")
except:
    pass

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class YOLOTrainer:
    """YOLO model trainer for breast cancer detection"""
    
    def __init__(self, dataset_path, model_size='n', device='auto'):
        self.dataset_path = Path(dataset_path)
        self.model_size = model_size  # n, s, m, l, x
        self.model = None
        self.results = None
        self.device = self._detect_device() if device == 'auto' else device
        
        # Define class names for 2-class breast cancer detection
        self.class_names = ['1', 'tumor']
        self.num_classes = 2
        
    def _detect_device(self):
        """Detect and return the best available device for training"""
        try:
            # Check for CUDA (NVIDIA GPU)
            if torch.cuda.is_available():
                device = 'cuda'
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"CUDA GPU detected: {gpu_name}")
                return device
            
            # Check for AMD GPU (ROCm support)
            # ROCm builds of PyTorch may expose CUDA API for compatibility
            try:
                # Try to detect AMD GPU through environment variables or other methods
                result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
                if result.returncode != 0:
                    # nvidia-smi failed, might be AMD GPU
                    # Check for ROCm installation
                    try:
                        result = subprocess.run(['rocm-smi'], capture_output=True, text=True, timeout=5)
                        if result.returncode == 0:
                            logger.info("AMD GPU detected (ROCm)")
                            # For ROCm, we still use 'cuda' as the device string in most cases
                            return 'cuda'
                    except (subprocess.TimeoutExpired, FileNotFoundError):
                        pass
            except Exception:
                pass
            
            # Check for Metal Performance Shaders (Apple Silicon)
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
                logger.info("MPS (Metal Performance Shaders) detected")
                return device
            
            # Default to CPU
            logger.info("No GPU detected, using CPU")
            return 'cpu'
            
        except ImportError:
            logger.warning("PyTorch not available for device detection, defaulting to CPU")
            return 'cpu'
        except Exception as e:
            logger.warning(f"Error detecting device: {str(e)}, defaulting to CPU")
            return 'cpu'
        
    def setup_yolo(self):
        """Setup YOLO model"""
        try:
            from ultralytics import YOLO
            # Initialize YOLO model
            model_name = f'yolov8{self.model_size}.pt'
            self.model = YOLO(model_name)
            
            logger.info(f"Initialized YOLO model: {model_name}")
            return True
            
        except ImportError:
            logger.error("ultralytics package not found. Please install with: pip install ultralytics")
            return False
        except Exception as e:
            logger.error(f"Error setting up YOLO: {str(e)}")
            return False
    
    def verify_dataset_config(self):
        """Verify that the dataset configuration is correct for 2-class detection"""
        try:
            config_file = self.dataset_path / "data.yaml"
            if not config_file.exists():
                logger.error(f"Dataset config file not found: {config_file}")
                return False
            
            import yaml
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
            
            # Check number of classes
            nc = config.get('nc', 0)
            names = config.get('names', [])
            
            if nc != self.num_classes:
                logger.error(f"Dataset configured for {nc} classes, but expecting {self.num_classes}")
                return False
            
            if len(names) != self.num_classes:
                logger.error(f"Dataset has {len(names)} class names, but expecting {self.num_classes}")
                return False
            
            # Verify class names match expected
            expected_names = self.class_names
            if names != expected_names:
                logger.warning(f"Class names in dataset: {names}")
                logger.warning(f"Expected class names: {expected_names}")
            
            logger.info(f"Dataset verified: {self.num_classes} classes - {names}")
            return True
            
        except Exception as e:
            logger.error(f"Error verifying dataset config: {str(e)}")
            return False
    
    def train_model(self, epochs=100, img_size=640, batch_size=16):
        """Train YOLO model"""
        if not self.model:
            if not self.setup_yolo():
                return None
        
        # Verify dataset configuration
        if not self.verify_dataset_config():
            logger.error("Dataset configuration verification failed!")
            return None
        
        try:
            # Training configuration
            config_file = self.dataset_path / "data.yaml"
            
            logger.info("Starting YOLO training...")
            logger.info(f"Using device: {self.device}")
            logger.info(f"Training for {self.num_classes} classes: {self.class_names}")
            
            # Train the model
            self.results = self.model.train(
                data=str(config_file),
                epochs=epochs,
                imgsz=img_size,
                batch=batch_size,
                device=self.device,  # Use detected device
                save=True,
                project=str(self.dataset_path / "models"),
                name="breast_cancer_yolo",
                exist_ok=True,
                verbose=True
            )
            
            logger.info("Training completed successfully!")
            return self.results
            
        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            return None
    
    def evaluate_model(self):
        """Evaluate trained model"""
        if not self.model:
            logger.error("No model available for evaluation")
            return None
        
        try:
            # Validate the model
            logger.info("Evaluating model...")
            
            val_results = self.model.val()
            
            # Create results directory
            results_dir = self.dataset_path / "results"
            results_dir.mkdir(exist_ok=True)
            
            # Save evaluation results
            eval_path = results_dir / "evaluation_results.json"
            eval_data = {
                'overall_metrics': {
                    'mAP50': float(val_results.box.map50),
                    'mAP50-95': float(val_results.box.map),
                    'precision': float(val_results.box.mp),
                    'recall': float(val_results.box.mr)
                },
                'class_names': self.class_names,
                'num_classes': self.num_classes
            }
            
            # Add per-class metrics if available
            if hasattr(val_results.box, 'maps') and val_results.box.maps is not None:
                eval_data['per_class_metrics'] = {}
                for i, class_name in enumerate(self.class_names):
                    if i < len(val_results.box.maps):
                        eval_data['per_class_metrics'][class_name] = {
                            'mAP50': float(val_results.box.maps[i])
                        }
            
            with open(eval_path, 'w') as f:
                json.dump(eval_data, f, indent=2)
            
            logger.info(f"Evaluation results saved: {eval_path}")
            logger.info(f"2-Class Detection Results:")
            logger.info(f"  Classes: {self.class_names}")
            logger.info(f"  Overall mAP50: {val_results.box.map50:.4f}")
            
            return val_results
            
        except Exception as e:
            logger.error(f"Error during evaluation: {str(e)}")
            return None
    
    def predict_on_test_set(self):
        """Run predictions on test set"""
        if not self.model:
            logger.error("No model available for prediction")
            return None
        
        try:
            test_images_path = self.dataset_path / "test" / "images"
            
            if not test_images_path.exists():
                logger.error(f"Test images path not found: {test_images_path}")
                return None
            
            # Get all test images (support multiple formats)
            test_images = []
            for ext in ["*.jpg", "*.jpeg", "*.png"]:
                test_images.extend(list(test_images_path.glob(ext)))
            
            if not test_images:
                logger.error("No test images found")
                return None
            
            logger.info(f"Running predictions on {len(test_images)} test images...")
            
            # Run predictions
            results = self.model(test_images, save=True, project=str(self.dataset_path / "results"), name="predictions")
            
            logger.info("Predictions completed!")
            return results
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            return None


def main():
    """Main function to train the YOLO model on the prepared dataset"""
    print("="*60)
    print("BREAST CANCER YOLO MODEL TRAINING")
    print("="*60)
    
    # Check if dataset exists
    dataset_path = Path("yolo_dataset")
    config_path = dataset_path / "data.yaml"
    
    if not config_path.exists():
        print("Error: Dataset configuration not found!")
        print("Please ensure the yolo_dataset folder contains data.yaml file.")
        return
    
    # Check dataset statistics
    print("\n1. Checking dataset...")
    train_images = dataset_path / "train" / "images"
    val_images = dataset_path / "valid" / "images"  # Changed from "val" to "valid"
    test_images = dataset_path / "test" / "images"
    
    train_count = len(list(train_images.glob("*.jpg"))) + len(list(train_images.glob("*.jpeg"))) + len(list(train_images.glob("*.png"))) if train_images.exists() else 0
    val_count = len(list(val_images.glob("*.jpg"))) + len(list(val_images.glob("*.jpeg"))) + len(list(val_images.glob("*.png"))) if val_images.exists() else 0
    test_count = len(list(test_images.glob("*.jpg"))) + len(list(test_images.glob("*.jpeg"))) + len(list(test_images.glob("*.png"))) if test_images.exists() else 0
    
    print(f"Dataset statistics:")
    print(f"  Training images: {train_count}")
    print(f"  Validation images: {val_count}")
    print(f"  Test images: {test_count}")
    print(f"  Total images: {train_count + val_count + test_count}")
    
    # Load and display dataset configuration
    with open(config_path, 'r') as f:
        import yaml
        dataset_config = yaml.safe_load(f)
    
    print(f"\nDataset Configuration:")
    print(f"  Number of classes: {dataset_config.get('nc', 'Unknown')}")
    print(f"  Class names: {dataset_config.get('names', 'Unknown')}")
    print(f"  Dataset type: {dataset_config.get('dataset_type', 'Unknown')}")
    
    if train_count == 0:
        print("Error: No training images found!")
        print("Please ensure the yolo_dataset contains properly formatted YOLO dataset.")
        return
    
    # Load configuration
    config_file_path = Path("config.yaml")
    device = 'auto'  # default value
    
    if config_file_path.exists():
        try:
            with open(config_file_path, 'r') as f:
                config = yaml.safe_load(f)
            device = config.get('training', {}).get('device', 'auto')
            print(f"Loaded device configuration: {device}")
        except Exception as e:
            print(f"Warning: Could not load config.yaml: {e}")
            print("Using default device detection")
    
    # Initialize trainer
    print("\n2. Initializing YOLO trainer...")
    trainer = YOLOTrainer(dataset_path, model_size='n', device=device)
    
    if not trainer.setup_yolo():
        print("Error: Failed to setup YOLO model!")
        return
    
    # Verify dataset configuration
    print("\n3. Verifying dataset configuration...")
    if not trainer.verify_dataset_config():
        print("Error: Dataset configuration is not correct!")
        return
    
    # Get training parameters from user
    print("\n4. Setting up training parameters...")
    
    try:
        epochs = int(input("Enter number of epochs (default 100): ") or "100")
        batch_size = int(input("Enter batch size (default 16): ") or "16")
        img_size = int(input("Enter image size (default 640): ") or "640")
    except ValueError:
        print("Using default parameters: epochs=100, batch_size=16, img_size=640")
        epochs = 100
        batch_size = 16
        img_size = 640
    
    print(f"\nTraining configuration:")
    print(f"  Model: YOLOv8n")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}")
    
    # Train the model
    print("\n5. Starting training...")
    results = trainer.train_model(epochs=epochs, img_size=img_size, batch_size=batch_size)
    
    if results:
        print("\n6. Training completed successfully!")
        
        # Evaluate the model
        print("\n7. Evaluating model...")
        eval_results = trainer.evaluate_model()
        
        if eval_results:
            print(f"Evaluation metrics:")
            print(f"  mAP50: {eval_results.box.map50:.4f}")
            print(f"  mAP50-95: {eval_results.box.map:.4f}")
            print(f"  Precision: {eval_results.box.mp:.4f}")
            print(f"  Recall: {eval_results.box.mr:.4f}")
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"Model saved in: {dataset_path / 'models'}")
        print(f"Results saved in: {dataset_path / 'results'}")
        
    else:
        print("\nTraining failed! Please check the logs for errors.")


if __name__ == "__main__":
    main()
