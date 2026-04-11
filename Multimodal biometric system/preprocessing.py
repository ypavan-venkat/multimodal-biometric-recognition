"""
Preprocessing Module
Handles image normalization and enhancement for biometric images.
"""

import numpy as np
import cv2
from PIL import Image, ImageEnhance


class BiometricPreprocessor:
    
    def __init__(self):
        pass

    # ========================
    # NORMALIZATION
    # ========================

    @staticmethod
    def normalize(image):
        return image.astype(np.float32) / 255.0

    @staticmethod
    def denormalize(image):
        return (image * 255.0).astype(np.uint8)

    # ========================
    # GRAYSCALE
    # ========================

    @staticmethod
    def to_grayscale(image):
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return image

    # ========================
    # IRIS
    # ========================

    @staticmethod
    def enhance_iris(image, normalize=True):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        clahe = cv2.createCLAHE(2.0, (8, 8))
        enhanced = clahe.apply(image)

        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)

        if normalize:
            enhanced = BiometricPreprocessor.normalize(enhanced)

        return enhanced

    # ========================
    # FINGER VEIN
    # ========================

    @staticmethod
    def enhance_finger_vein(image, normalize=True):
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        clahe = cv2.createCLAHE(2.0, (8, 8))
        enhanced = clahe.apply(image)

        kernel = cv2.getGaborKernel((21, 21), 3, 0, 3, 0.5, 0)
        enhanced = cv2.filter2D(enhanced, cv2.CV_32F, kernel)

        enhanced = cv2.convertScaleAbs(enhanced)
        enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)

        kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        enhanced = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel_morph)

        if normalize:
            enhanced = BiometricPreprocessor.normalize(enhanced)

        return enhanced

    # ========================
    # FACE (FIXED PART)
    # ========================

    @staticmethod
    def enhance_face(image, normalize=True):
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        # ✅ FIXED OpenCV function (NO named arguments)
        enhanced = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)

        img_pil = Image.fromarray(enhanced)
        enhancer = ImageEnhance.Contrast(img_pil)
        enhanced = np.array(enhancer.enhance(1.2))

        if normalize:
            enhanced = BiometricPreprocessor.normalize(enhanced)

        return enhanced

    # ========================
    # MAIN PIPELINE
    # ========================

    @staticmethod
    def preprocess(image, modality, enhance=True, normalize=True, target_size=(224, 224)):
        import numpy as np
        from PIL import Image

        # Resize
        if target_size:
            image = np.array(Image.fromarray(image).resize(target_size))

        # Enhance
        if enhance:
            if modality == 'face':
                image = BiometricPreprocessor.enhance_face(image, normalize)
            elif modality == 'iris':
                image = BiometricPreprocessor.enhance_iris(image, normalize)
            elif modality == 'finger_vein':
                image = BiometricPreprocessor.enhance_finger_vein(image, normalize)
        elif normalize:
            image = BiometricPreprocessor.normalize(image)

        # Convert to 3 channels for compatibility with ResNet
        if len(image.shape) == 2:
            # Grayscale (H, W) to 3-channel (H, W, 3)
            image = np.stack([image]*3, axis=-1)
        elif len(image.shape) == 3 and image.shape[2] == 1:
            # Single channel (H, W, 1) to 3-channel (H, W, 3)
            image = np.concatenate([image]*3, axis=2)

        return image

    @staticmethod
    def batch_preprocess(images, modality, enhance=True, normalize=True, target_size=(224, 224)):
        return np.array([
            BiometricPreprocessor.preprocess(img, modality, enhance, normalize, target_size)
            for img in images
        ])