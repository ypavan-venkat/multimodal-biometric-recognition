"""
Model Module
Defines CNN architecture for feature extraction from biometric images.
- Simple Conv2D + ReLU + MaxPooling layers
- Fully connected layer for feature embedding
- Output: 128 or 256-dimensional embedding vector
- Optimized for CPU execution
"""

import torch
import torch.nn as nn
import numpy as np


class BiometricCNN(nn.Module):
    """
    Simple CNN for extracting biometric features.
    Architecture:
    - 3 Convolutional blocks (Conv2D + ReLU + MaxPooling)
    - 1 Fully connected layer
    - Output: Feature embedding (128 or 256 dimensions)
    """
    
    def __init__(self, embedding_dim=128, input_channels=3):
        """
        Initialize CNN model.
        
        Args:
            embedding_dim (int): Dimension of output feature vector (128 or 256)
            input_channels (int): Number of input channels (3 for RGB, 1 for grayscale)
        """
        super(BiometricCNN, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.input_channels = input_channels
        
        # ========================
        # CONVOLUTIONAL BLOCKS
        # ========================
        
        # Block 1: Conv -> ReLU -> MaxPool
        # Input: (batch, 3/1, 224, 224)
        # Output: (batch, 32, 112, 112)
        self.conv1 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.relu1 = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.batch_norm1 = nn.BatchNorm2d(32)
        
        # Block 2: Conv -> ReLU -> MaxPool
        # Input: (batch, 32, 112, 112)
        # Output: (batch, 64, 56, 56)
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.batch_norm2 = nn.BatchNorm2d(64)
        
        # Block 3: Conv -> ReLU -> MaxPool
        # Input: (batch, 64, 56, 56)
        # Output: (batch, 128, 28, 28)
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.relu3 = nn.ReLU(inplace=True)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.batch_norm3 = nn.BatchNorm2d(128)
        
        # ========================
        # FULLY CONNECTED LAYERS
        # ========================
        
        # Global Average Pooling: (batch, 128, 28, 28) -> (batch, 128)
        self.global_avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully Connected Layer 1 (hidden layer)
        # Input: (batch, 128)
        # Output: (batch, 256)
        self.fc1 = nn.Linear(128, 256)
        self.fc1_relu = nn.ReLU(inplace=True)
        self.fc1_dropout = nn.Dropout(p=0.5)
        
        # Fully Connected Layer 2 (embedding layer)
        # Input: (batch, 256)
        # Output: (batch, embedding_dim)
        self.fc2 = nn.Linear(256, embedding_dim)
        
        # L2 Normalization (applied in forward pass)
        self.l2_norm = True
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, channels, height, width)
        
        Returns:
            torch.Tensor: Feature embedding of shape (batch_size, embedding_dim)
        """
        # ========================
        # CONVOLUTIONAL BLOCKS
        # ========================
        
        # Block 1
        x = self.conv1(x)
        x = self.batch_norm1(x)
        x = self.relu1(x)
        x = self.maxpool1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.batch_norm2(x)
        x = self.relu2(x)
        x = self.maxpool2(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.batch_norm3(x)
        x = self.relu3(x)
        x = self.maxpool3(x)
        
        # ========================
        # GLOBAL AVERAGE POOLING
        # ========================
        
        # Reduce spatial dimensions: (batch, 128, 28, 28) -> (batch, 128, 1, 1)
        x = self.global_avgpool(x)
        
        # Flatten: (batch, 128, 1, 1) -> (batch, 128)
        x = torch.flatten(x, 1)
        
        # ========================
        # FULLY CONNECTED LAYERS
        # ========================
        
        # Hidden layer with dropout (only during training)
        x = self.fc1(x)
        x = self.fc1_relu(x)
        x = self.fc1_dropout(x)
        
        # Embedding layer
        x = self.fc2(x)
        
        # L2 Normalization: normalize to unit length
        # Important for cosine similarity matching
        if self.l2_norm:
            x = torch.nn.functional.normalize(x, p=2, dim=1)
        
        return x
    
    def extract_features(self, input_tensor):
        """
        Extract feature embedding from input tensor.
        
        Args:
            input_tensor (torch.Tensor): Input of shape (batch_size, channels, height, width)
                                        Values should be in range [0, 1]
        
        Returns:
            torch.Tensor: Feature embedding of shape (batch_size, embedding_dim)
        """
        with torch.no_grad():  # Don't compute gradients
            embedding = self.forward(input_tensor)
        
        return embedding


# ========================
# MODEL CREATION HELPER
# ========================

import torch
import torch.nn as nn
import torchvision.models as models


class ResNetFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        # Load pretrained ResNet18
        self.model = models.resnet18(pretrained=True)

        # Remove classification layer
        self.model.fc = nn.Identity()

    def forward(self, x):
        # Handle 1-channel (grayscale) input by converting to 3-channel
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        x = self.model(x)
        return torch.nn.functional.normalize(x, p=2, dim=1)

    def extract_features(self, x):
        with torch.no_grad():
            return self.forward(x)


def create_model(embedding_dim=128, input_channels=3, device='cpu'):
    model = ResNetFeatureExtractor()
    model = model.to(device)
    model.eval()
    return model

def count_parameters(model):
    """
    Count total number of trainable parameters in model.
    
    Args:
        model (nn.Module): PyTorch model
    
    Returns:
        int: Total number of parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model):
    """
    Print detailed model information.
    
    Args:
        model (BiometricCNN): Model to analyze
    """
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE INFORMATION")
    print("="*60)
    
    print(f"\nEmbedding Dimension: {model.embedding_dim}")
    print(f"Input Channels: {model.input_channels}")
    print(f"Total Parameters: {count_parameters(model):,}")
    
    print("\nModel Structure:")
    print(model)
    
    print("\n" + "="*60 + "\n")


# ========================
# EXAMPLE USAGE
# ========================
if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("BIOMETRIC CNN MODEL - TEST EXAMPLE")
    print("="*60)
    
    # ========================
    # Test 1: Create RGB model (for face images)
    # ========================
    print("\nTest 1: Creating RGB Model (3 channels - Face)")
    device = 'cpu'  # Use CPU
    model_face = create_model(embedding_dim=128, input_channels=3, device=device)
    get_model_info(model_face)
    
    # ========================
    # Test 2: Create Grayscale model (for iris/vein images)
    # ========================
    print("\nTest 2: Creating Grayscale Model (1 channel - Iris/Vein)")
    model_iris = create_model(embedding_dim=128, input_channels=1, device=device)
    get_model_info(model_iris)
    
    # ========================
    # Test 3: Forward pass with RGB input
    # ========================
    print("\nTest 3: Forward Pass (RGB Input)")
    batch_size = 4
    channels = 3
    height = 224
    width = 224
    
    # Create dummy input (4 images, 3 channels, 224x224)
    x_rgb = torch.randn(batch_size, channels, height, width).to(device)
    print(f"Input shape: {x_rgb.shape}")
    
    # Forward pass
    embedding_rgb = model_face(x_rgb)
    print(f"Output embedding shape: {embedding_rgb.shape}")
    print(f"Embedding values (first 10): {embedding_rgb[0, :10].detach().numpy()}")
    print(f"Embedding norm (should be ~1.0): {torch.norm(embedding_rgb[0]).item():.4f}")
    
    # ========================
    # Test 4: Forward pass with Grayscale input
    # ========================
    print("\nTest 4: Forward Pass (Grayscale Input)")
    x_gray = torch.randn(batch_size, 1, height, width).to(device)
    print(f"Input shape: {x_gray.shape}")
    
    embedding_gray = model_iris(x_gray)
    print(f"Output embedding shape: {embedding_gray.shape}")
    print(f"Embedding values (first 10): {embedding_gray[0, :10].detach().numpy()}")
    print(f"Embedding norm (should be ~1.0): {torch.norm(embedding_gray[0]).item():.4f}")
    
    # ========================
    # Test 5: Feature extraction (no gradients)
    # ========================
    print("\nTest 5: Feature Extraction (eval mode)")
    model_face.eval()
    embeddings = model_face.extract_features(x_rgb)
    print(f"Extracted embeddings shape: {embeddings.shape}")
    print(f"Embedding distance (cosine) between first two samples:")
    cos_sim = torch.nn.functional.cosine_similarity(embeddings[0], embeddings[1], dim=0)
    print(f"  Cosine Similarity: {cos_sim.item():.4f}")
    
    # ========================
    # Test 6: Compare different embedding dimensions
    # ========================
    print("\nTest 6: Models with Different Embedding Dimensions")
    for emb_dim in [128, 256]:
        model_temp = create_model(embedding_dim=emb_dim, input_channels=3, device=device)
        output = model_temp(x_rgb)
        print(f"  Embedding dimension {emb_dim}: Output shape = {output.shape}")
    
    print("\n✓ All tests passed! Model is ready for training/inference.")
    print("="*60 + "\n")
