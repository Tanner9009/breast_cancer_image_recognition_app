#!/usr/bin/env python3
"""
YOLO Object Detection Dataset Splitter with Bounding Box Extraction

This script processes breast cancer dataset and extracts bounding boxes from ROI masks
to create proper YOLO object detection format.
"""

import os
import pandas as pd
import shutil
from pathlib import Path
import random
from collections import defaultdict
import json
import argparse
from typing import Dict, List, Tuple, Optional
import cv2
import numpy as np

class YOLOObjectDetectionSplitter:
    def __init__(self, dataset_root: str, output_dir: str, include_calc: bool = True):
        self.dataset_root = Path(dataset_root)
        self.output_dir = Path(output_dir)
        self.jpeg_dir = self.dataset_root / "jpeg"
        self.csv_dir = self.dataset_root / "csv"
        self.include_calc = include_calc
        
        # Create output directories
        self.output_dir.mkdir(exist_ok=True)
        for split in ['train', 'val', 'test']:
            (self.output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
            (self.output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Load DICOM info for image dimensions
        self.dicom_info = pd.read_csv(self.csv_dir / "dicom_info.csv")
        print(f"Loaded DICOM info with {len(self.dicom_info)} entries")
    
    def load_csv_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load and combine CSV files."""
        # Load mass data
        mass_train_csv = self.csv_dir / "mass_case_description_train_set.csv"
        mass_test_csv = self.csv_dir / "mass_case_description_test_set.csv"
        
        mass_train_df = pd.read_csv(mass_train_csv)
        mass_test_df = pd.read_csv(mass_test_csv)
        
        # Add source and abnormality type information
        mass_train_df['source'] = 'train'
        mass_test_df['source'] = 'test'
        mass_train_df['data_type'] = 'mass'
        mass_test_df['data_type'] = 'mass'
        
        combined_train = mass_train_df
        combined_test = mass_test_df
        
        if self.include_calc:
            # Load calcification data
            calc_train_csv = self.csv_dir / "calc_case_description_train_set.csv"
            calc_test_csv = self.csv_dir / "calc_case_description_test_set.csv"
            
            calc_train_df = pd.read_csv(calc_train_csv)
            calc_test_df = pd.read_csv(calc_test_csv)
            
            # Add source and abnormality type information
            calc_train_df['source'] = 'train'
            calc_test_df['source'] = 'test'
            calc_train_df['data_type'] = 'calc'
            calc_test_df['data_type'] = 'calc'
            
            # Rename calc-specific columns to match mass columns
            calc_rename_map = {
                'calc type': 'mass shape',
                'calc distribution': 'mass margins',
                'breast density': 'breast_density'
            }
            calc_train_df = calc_train_df.rename(columns=calc_rename_map)
            calc_test_df = calc_test_df.rename(columns=calc_rename_map)
            
            # Combine with mass data
            combined_train = pd.concat([mass_train_df, calc_train_df], ignore_index=True)
            combined_test = pd.concat([mass_test_df, calc_test_df], ignore_index=True)
        
        return combined_train, combined_test
    
    def find_jpeg_files(self) -> Dict[str, str]:
        """Create a mapping from UID paths to actual JPEG file paths."""
        jpeg_mapping = {}
        
        print("Scanning JPEG files...")
        for jpeg_file in self.jpeg_dir.rglob("*.jpg"):
            uid_parts = jpeg_file.parent.name
            jpeg_mapping[uid_parts] = str(jpeg_file)
        
        print(f"Found {len(jpeg_mapping)} JPEG files")
        return jpeg_mapping
    
    def extract_uid_from_path(self, dicom_path: str) -> str:
        """Extract UID from DICOM path format."""
        parts = dicom_path.split('/')
        if len(parts) >= 3:
            return parts[2]
        return None
    
    def get_image_dimensions(self, uid: str) -> Tuple[int, int]:
        """Get image dimensions from DICOM info."""
        # Find the DICOM info for this UID
        matching_dicom = self.dicom_info[self.dicom_info['image_path'].str.contains(uid, na=False)]
        
        if not matching_dicom.empty:
            row = matching_dicom.iloc[0]
            return int(row['Columns']), int(row['Rows'])
        
        # If not found, try to read the actual image
        jpeg_files = list(self.jpeg_dir.glob(f"**/{uid}/*.jpg"))
        if jpeg_files:
            img = cv2.imread(str(jpeg_files[0]))
            if img is not None:
                return img.shape[1], img.shape[0]  # width, height
        
        # Default fallback
        return 2048, 2048
    
    def extract_bounding_box_from_mask(self, mask_path: str, original_width: int, original_height: int) -> Optional[Tuple[float, float, float, float]]:
        """
        Extract bounding box from ROI mask image.
        Returns normalized YOLO format: (x_center, y_center, width, height)
        """
        try:
            mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_img is None:
                return None
            
            # Threshold the mask to create binary image
            _, binary_mask = cv2.threshold(mask_img, 127, 255, cv2.THRESH_BINARY)
            
            # Find contours
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
            
            # Get bounding box from largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Convert to YOLO format (normalized coordinates)
            mask_height, mask_width = binary_mask.shape
            
            # Scale coordinates to original image size if mask is different size
            scale_x = original_width / mask_width
            scale_y = original_height / mask_height
            
            # Scale bounding box
            x_scaled = x * scale_x
            y_scaled = y * scale_y
            w_scaled = w * scale_x
            h_scaled = h * scale_y
            
            # Convert to YOLO format (center coordinates, normalized)
            x_center = (x_scaled + w_scaled / 2) / original_width
            y_center = (y_scaled + h_scaled / 2) / original_height
            width_norm = w_scaled / original_width
            height_norm = h_scaled / original_height
            
            # Ensure coordinates are within bounds
            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            width_norm = max(0, min(1, width_norm))
            height_norm = max(0, min(1, height_norm))
            
            return (x_center, y_center, width_norm, height_norm)
            
        except Exception as e:
            print(f"Error extracting bounding box from {mask_path}: {e}")
            return None
    
    def create_label_mapping(self) -> Dict[str, int]:
        """Create label mapping for detection - combined abnormality type and pathology."""
        if self.include_calc:
            return {
                'mass_benign': 0,
                'mass_malignant': 1,
                'calc_benign': 2,
                'calc_malignant': 3
            }
        else:
            return {
                'mass_benign': 0,
                'mass_malignant': 1
            }
    
    def process_annotations(self, df: pd.DataFrame, jpeg_mapping: Dict[str, str]) -> List[Dict]:
        """Process CSV annotations and extract bounding boxes."""
        processed_data = []
        label_mapping = self.create_label_mapping()
        
        unmatched_count = 0
        bbox_extracted_count = 0
        
        for idx, row in df.iterrows():
            # Extract UIDs from paths
            print(f"Processing row {idx + 1}/{len(df)}: {row['patient_id']} - {row['abnormality id']}")
            original_uid = self.extract_uid_from_path(row['image file path'])
            mask_uid = self.extract_uid_from_path(row['ROI mask file path'])
            
            if original_uid and original_uid in jpeg_mapping and mask_uid:
                original_jpeg_path = jpeg_mapping[original_uid]
                
                # Find mask image
                mask_dir = self.jpeg_dir / mask_uid
                mask_files = list(mask_dir.glob("*.jpg"))
                
                if mask_files:
                    # Use the first mask file (usually there are 2: image and mask)
                    # The mask is typically the second file (ends with different number)
                    mask_file = None
                    for mf in mask_files:
                        # Try to identify mask by filename pattern or by checking if it's binary
                        test_img = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
                        if test_img is not None:
                            # Check if image is likely a mask (mostly binary values)
                            unique_vals = len(np.unique(test_img))
                            if unique_vals <= 10:  # Likely a mask
                                mask_file = mf
                                break
                    
                    if mask_file is None and mask_files:
                        # Fallback: use the last file (often the mask)
                        mask_file = mask_files[-1]
                    
                    if mask_file:
                        # Get original image dimensions
                        original_width, original_height = self.get_image_dimensions(original_uid)
                        
                        # Extract bounding box
                        bbox = self.extract_bounding_box_from_mask(str(mask_file), original_width, original_height)
                        
                        if bbox:
                            bbox_extracted_count += 1
                            
                            # Create unique identifier
                            data_type = row.get('data_type', 'mass')
                            image_id = f"{data_type}_{row['patient_id']}_{row['left or right breast']}_{row['image view']}_{row['abnormality id']}"
                            
                            # Determine class based on abnormality type and pathology combination
                            abnormality_type = row['abnormality type']
                            pathology = row['pathology']
                            
                            # Map pathology to benign/malignant
                            if pathology in ['BENIGN', 'BENIGN_WITHOUT_CALLBACK']:
                                pathology_label = 'benign'
                            elif pathology == 'MALIGNANT':
                                pathology_label = 'malignant'
                            else:
                                pathology_label = 'benign'  # default fallback
                            
                            # Normalize abnormality type for consistent labeling
                            if abnormality_type == 'calcification':
                                abnormality_type = 'calc'
                            
                            # Create combined label
                            combined_label = f"{abnormality_type}_{pathology_label}"
                            class_id = label_mapping.get(combined_label, 0)
                            
                            processed_data.append({
                                'image_id': image_id,
                                'jpeg_path': original_jpeg_path,
                                'patient_id': row['patient_id'],
                                'pathology': row['pathology'],
                                'class_id': class_id,
                                'bbox': bbox,
                                'mass_shape': row['mass shape'],
                                'mass_margins': row['mass margins'],
                                'assessment': row['assessment'],
                                'subtlety': row['subtlety'],
                                'breast_side': row['left or right breast'],
                                'view': row['image view'],
                                'source': row['source'],
                                'data_type': data_type,
                                'abnormality_type': row['abnormality type'],
                                'image_dimensions': (original_width, original_height)
                            })
                        else:
                            print(f"Could not extract bbox for {row['patient_id']}")
            else:
                unmatched_count += 1
        
        print(f"Processed {len(processed_data)} images with bounding boxes")
        print(f"Bounding boxes extracted: {bbox_extracted_count}")
        print(f"Unmatched: {unmatched_count}")
        return processed_data
    
    def split_data(self, processed_data: List[Dict], train_ratio: float = 0.7, 
                   val_ratio: float = 0.15, test_ratio: float = 0.15) -> Dict[str, List[Dict]]:
        """Split data into train/validation/test sets ensuring patient-level splitting."""
        
        # Group by patient to ensure patient-level splitting
        patient_data = defaultdict(list)
        for item in processed_data:
            patient_data[item['patient_id']].append(item)
        
        patients = list(patient_data.keys())
        random.shuffle(patients)
        
        n_patients = len(patients)
        n_train = int(n_patients * train_ratio)
        n_val = int(n_patients * val_ratio)
        
        train_patients = patients[:n_train]
        val_patients = patients[n_train:n_train + n_val]
        test_patients = patients[n_train + n_val:]
        
        splits = {
            'train': [],
            'val': [],
            'test': []
        }
        
        # Assign data based on patient splits
        for patient in train_patients:
            splits['train'].extend(patient_data[patient])
        
        for patient in val_patients:
            splits['val'].extend(patient_data[patient])
        
        for patient in test_patients:
            splits['test'].extend(patient_data[patient])
        
        print(f"Data split - Train: {len(splits['train'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}")
        print(f"Patient split - Train: {len(train_patients)}, Val: {len(val_patients)}, Test: {len(test_patients)}")
        
        # Show distribution by data type
        if self.include_calc:
            for split_name, data_list in splits.items():
                mass_count = sum(1 for item in data_list if item['data_type'] == 'mass')
                calc_count = sum(1 for item in data_list if item['data_type'] == 'calc')
                print(f"{split_name} - Mass: {mass_count}, Calc: {calc_count}")
        
        return splits
    
    def copy_files_and_create_labels(self, splits: Dict[str, List[Dict]]):
        """Copy image files and create YOLO object detection label files."""
        
        for split_name, data_list in splits.items():
            print(f"Processing {split_name} split...")
            
            for item in data_list:
                # Copy image file
                src_image = item['jpeg_path']
                dst_image = self.output_dir / split_name / 'images' / f"{item['image_id']}.jpg"
                
                try:
                    shutil.copy2(src_image, dst_image)
                    
                    # Create YOLO label file (object detection format)
                    label_file = self.output_dir / split_name / 'labels' / f"{item['image_id']}.txt"
                    with open(label_file, 'w') as f:
                        # YOLO format: class_id x_center y_center width height
                        bbox = item['bbox']
                        f.write(f"{item['class_id']} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
                        
                except Exception as e:
                    print(f"Error processing {item['image_id']}: {e}")
    
    def create_dataset_yaml(self, splits: Dict[str, List[Dict]]):
        """Create YOLO dataset configuration file."""
        
        # Count classes and pathology
        class_counts = defaultdict(int)
        pathology_counts = defaultdict(int)
        
        for split_data in splits.values():
            for item in split_data:
                class_counts[item['abnormality_type']] += 1
                pathology_counts[item['pathology']] += 1
        
        dataset_type = "Mass + Calcification Detection" if self.include_calc else "Mass Detection"
        
        if self.include_calc:
            class_names = ['mass_benign', 'mass_malignant', 'calc_benign', 'calc_malignant']
        else:
            class_names = ['mass_benign', 'mass_malignant']
        
        yaml_content = f"""# Breast Cancer {dataset_type} Dataset for YOLO
path: {self.output_dir.absolute()}
train: train/images
val: val/images
test: test/images

# Classes (for object detection)
nc: {len(class_names)}  # number of classes
names: {class_names}  # class names

# Dataset statistics
dataset_type: "{dataset_type}"
total_images: {sum(len(data) for data in splits.values())}
train_images: {len(splits['train'])}
val_images: {len(splits['val'])}
test_images: {len(splits['test'])}

# Class distribution (by abnormality type)
class_distribution:
{chr(10).join(f"  {k}: {v}" for k, v in class_counts.items())}

# Pathology distribution
pathology_distribution:
{chr(10).join(f"  {k}: {v}" for k, v in pathology_counts.items())}
"""
        
        with open(self.output_dir / 'dataset.yaml', 'w') as f:
            f.write(yaml_content)
    
    def create_metadata(self, splits: Dict[str, List[Dict]]):
        """Create detailed metadata files."""
        
        metadata = {
            'dataset_info': {
                'total_images': sum(len(data) for data in splits.values()),
                'total_patients': len(set(item['patient_id'] for split_data in splits.values() for item in split_data)),
                'splits': {split: len(data) for split, data in splits.items()},
                'includes_calcifications': self.include_calc,
                'format': 'YOLO object detection',
                'has_bounding_boxes': True
            },
            'class_mapping': self.create_label_mapping(),
            'splits': splits
        }
        
        with open(self.output_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        # Create summary statistics
        stats = {
            'total_images': sum(len(data) for data in splits.values()),
            'includes_calcifications': self.include_calc,
            'format': 'YOLO object detection with bounding boxes',
            'splits': {}
        }
        
        for split_name, data_list in splits.items():
            pathology_counts = defaultdict(int)
            class_counts = defaultdict(int)
            assessment_counts = defaultdict(int)
            
            for item in data_list:
                pathology_counts[item['pathology']] += 1
                class_counts[item['abnormality_type']] += 1
                assessment_counts[item['assessment']] += 1
            
            stats['splits'][split_name] = {
                'total': len(data_list),
                'pathology_distribution': dict(pathology_counts),
                'class_distribution': dict(class_counts),
                'assessment_distribution': dict(assessment_counts)
            }
        
        with open(self.output_dir / 'statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)
    
    def run(self, train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15):
        """Main execution function."""
        dataset_type = "Mass + Calcification Detection" if self.include_calc else "Mass Detection"
        print(f"Starting YOLO object detection dataset preparation for {dataset_type}...")
        
        # Set random seed for reproducibility
        random.seed(42)
        
        # Load CSV data
        print("Loading CSV data...")
        train_df, test_df = self.load_csv_data()
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        
        # Find JPEG files
        jpeg_mapping = self.find_jpeg_files()
        
        # Process annotations and extract bounding boxes
        print("Processing annotations and extracting bounding boxes...")
        processed_data = self.process_annotations(combined_df, jpeg_mapping)
        
        if not processed_data:
            print("No data with bounding boxes found!")
            return
        
        # Split data
        print("Splitting data...")
        splits = self.split_data(processed_data, train_ratio, val_ratio, test_ratio)
        
        # Copy files and create labels
        print("Copying files and creating YOLO labels...")
        self.copy_files_and_create_labels(splits)
        
        # Create configuration files
        print("Creating configuration files...")
        self.create_dataset_yaml(splits)
        self.create_metadata(splits)
        
        print(f"YOLO object detection dataset preparation completed!")
        print(f"Output directory: {self.output_dir}")
        print(f"Train images: {len(splits['train'])}")
        print(f"Validation images: {len(splits['val'])}")
        print(f"Test images: {len(splits['test'])}")
        print(f"Format: YOLO object detection with bounding boxes")


def main():
    parser = argparse.ArgumentParser(description='Create YOLO object detection dataset with bounding boxes')
    parser.add_argument('--dataset_root', type=str, 
                       default='/home/tobi/Documents/Licenta/licenta2/img_dataset',
                       help='Root directory of the dataset')
    parser.add_argument('--output_dir', type=str,
                       default='/home/tobi/Documents/Licenta/licenta2/yolo_dataset',
                       help='Output directory for YOLO dataset')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Ratio for training set')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Ratio for validation set')
    parser.add_argument('--test_ratio', type=float, default=0.15,
                       help='Ratio for test set')
    parser.add_argument('--mass_only', action='store_true',
                       help='Only process mass data, exclude calcifications')
    
    args = parser.parse_args()
    
    # Validate ratios
    if abs(args.train_ratio + args.val_ratio + args.test_ratio - 1.0) > 0.001:
        print("Error: Train, validation, and test ratios must sum to 1.0")
        return
    
    include_calc = not args.mass_only
    splitter = YOLOObjectDetectionSplitter(args.dataset_root, args.output_dir, include_calc)
    splitter.run(args.train_ratio, args.val_ratio, args.test_ratio)


if __name__ == "__main__":
    main()
