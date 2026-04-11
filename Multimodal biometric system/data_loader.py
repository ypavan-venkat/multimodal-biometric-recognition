"""
Data Loader Module
Loads biometric images from organized folder structure:
- data/face/
- data/iris/
- data/finger_vein/
"""

import os
import numpy as np
from PIL import Image
from pathlib import Path


class BiometricDataLoader:
    """
    Loads biometric images from data folders.
    Supports Face, Iris, and Finger Vein modalities.
    """
    
    def __init__(self, data_root="data"):
        """
        Initialize data loader.
        
        Args:
            data_root (str): Root directory containing data/face/, data/iris/, data/finger_vein/
        """
        self.data_root = Path(data_root)
        self.modalities = {
            'face': self.data_root / 'face',
            'iris': self.data_root / 'iris',
            'finger_vein': self.data_root / 'finger_vein'
        }
        
        # Supported image formats
        self.image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    def get_image_paths(self, modality):
        """
        Get all image paths for a specific modality.
        
        Args:
            modality (str): One of 'face', 'iris', 'finger_vein'
        
        Returns:
            list: List of image file paths
        """
        if modality not in self.modalities:
            raise ValueError(f"Invalid modality: {modality}. Choose from {list(self.modalities.keys())}")
        
        modality_path = self.modalities[modality]
        
        # Check if folder exists
        if not modality_path.exists():
            print(f"Warning: {modality_path} does not exist. Creating empty list.")
            return []
        
        # Find all image files
        image_paths = []
        for file in modality_path.rglob('*'):  # rglob searches recursively
            if file.is_file() and file.suffix.lower() in self.image_extensions:
                image_paths.append(str(file))
        
        print(f"Found {len(image_paths)} images in {modality}")
        return sorted(image_paths)
    
    def load_image(self, image_path, grayscale=False):
        """
        Load a single image as numpy array.
        
        Args:
            image_path (str): Path to image file
            grayscale (bool): Convert to grayscale if True
        
        Returns:
            np.ndarray: Image as array with shape (H, W, C) or (H, W) if grayscale
        """
        try:
            # Open image with PIL
            img = Image.open(image_path)
            
            # Convert to grayscale if needed
            if grayscale:
                img = img.convert('L')  # 'L' = grayscale
            else:
                img = img.convert('RGB')  # Ensure RGB format
            
            # Convert to numpy array
            img_array = np.array(img)
            
            return img_array
        
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None
    
    def load_modality_dataset(self, modality, grayscale=False, resize_to=None):
        """
        Load all images for a specific modality.
        
        Args:
            modality (str): One of 'face', 'iris', 'finger_vein'
            grayscale (bool): Convert images to grayscale
            resize_to (tuple): Resize images to (height, width), e.g., (224, 224)
        
        Returns:
            dict: {
                'images': list of numpy arrays,
                'paths': list of file paths,
                'labels': list of person IDs (based on folder names)
            }
        """
        image_paths = self.get_image_paths(modality)
        
        if not image_paths:
            print(f"No images found for {modality}")
            return {'images': [], 'paths': [], 'labels': []}
        
        images = []
        labels = []
        valid_paths = []
        
        for image_path in image_paths:
            # Load image
            img = self.load_image(image_path, grayscale=grayscale)
            
            if img is None:
                continue
            
            # Resize if specified
            if resize_to is not None:
                img_pil = Image.fromarray(img)
                img_pil = img_pil.resize(resize_to, Image.Resampling.LANCZOS)
                img = np.array(img_pil)
            
            images.append(img)
            valid_paths.append(image_path)
            
            # Extract label from folder structure (e.g., person_001)
            # Assuming structure: data/modality/person_id/image.jpg
            folder_name = Path(image_path).parent.name
            labels.append(folder_name)
        
        print(f"Loaded {len(images)} images for {modality}")
        
        return {
            'images': images,
            'paths': valid_paths,
            'labels': labels
        }
    
    def load_all_modalities(self, grayscale_dict=None, resize_to=None):
        """
        Load images from all modalities at once.
        
        Args:
            grayscale_dict (dict): {'face': False, 'iris': True, 'finger_vein': True}
            resize_to (tuple): Resize all images to (height, width)
        
        Returns:
            dict: {
                'face': {...},
                'iris': {...},
                'finger_vein': {...}
            }
        """
        if grayscale_dict is None:
            grayscale_dict = {
                'face': False,        # Face images stay RGB
                'iris': True,         # Iris images are grayscale
                'finger_vein': True   # Finger vein images are grayscale
            }
        
        all_data = {}
        for modality in self.modalities.keys():
            all_data[modality] = self.load_modality_dataset(
                modality=modality,
                grayscale=grayscale_dict.get(modality, False),
                resize_to=resize_to
            )
        
        return all_data
    
    def get_dataset_info(self):
        """Print information about available datasets."""
        print("\n" + "="*50)
        print("BIOMETRIC DATASET INFORMATION")
        print("="*50)
        
        for modality, path in self.modalities.items():
            if path.exists():
                num_images = len(list(path.rglob('*')))
                num_folders = len(list(path.iterdir()))
                print(f"\n{modality.upper()}:")
                print(f"  Path: {path}")
                print(f"  Folders: {num_folders}")
                print(f"  Total files: {num_images}")
            else:
                print(f"\n{modality.upper()}:")
                print(f"  Path: {path}")
                print(f"  Status: NOT FOUND")
        
        print("\n" + "="*50 + "\n")


# ========================
# EXAMPLE USAGE
# ========================
if __name__ == "__main__":
    # Initialize loader
    loader = BiometricDataLoader(data_root="data")
    
    # Option 1: Check what datasets are available
    loader.get_dataset_info()
    
    # Option 2: Load a single modality with preprocessing
    print("\nLoading Face dataset...")
    face_data = loader.load_modality_dataset(
        modality='face',
        grayscale=False,
        resize_to=(224, 224)
    )
    print(f"Face images shape: {[img.shape for img in face_data['images'][:3]]}")  # Show first 3
    
    # Option 3: Load all modalities at once
    print("\nLoading all modalities...")
    all_data = loader.load_all_modalities(resize_to=(224, 224))
    for modality, data in all_data.items():
        print(f"{modality}: {len(data['images'])} images loaded")
