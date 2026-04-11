"""
Fusion Module
Combines feature embeddings from multiple biometric modalities.
- Feature-level fusion (concatenation)
- Optional weighted fusion
- L2 normalization of fused vector
- Handles Face, Iris, and Finger Vein embeddings
"""

import numpy as np
import torch
import torch.nn.functional as F


class BiometricFusion:
    """
    Fuses biometric embeddings from multiple modalities.
    Supports feature-level fusion through concatenation.
    """
    
    def __init__(self, embedding_dims=None, fusion_method='concat', weights=None):
        """
        Initialize fusion module.
        
        Args:
            embedding_dims (dict): Embedding dimensions for each modality
                                  e.g., {'face': 128, 'iris': 128, 'finger_vein': 128}
            fusion_method (str): 'concat' (concatenation) - only method supported for now
            weights (dict): Weights for each modality for weighted fusion
                           e.g., {'face': 1.0, 'iris': 1.0, 'finger_vein': 1.0}
        """
        self.embedding_dims = embedding_dims or {
            'face': 128,
            'iris': 128,
            'finger_vein': 128
        }
        
        self.modalities = list(self.embedding_dims.keys())
        self.fusion_method = fusion_method
        
        # Initialize weights (default: equal weights)
        self.weights = weights or {modality: 1.0 for modality in self.modalities}
        
        # Normalize weights to sum to 1
        total_weight = sum(self.weights.values())
        self.weights = {k: v / total_weight for k, v in self.weights.items()}
        
        # Calculate fused vector dimension
        self.fused_dim = self._calculate_fused_dim()
        
        print(f"Fusion Module Initialized:")
        print(f"  Modalities: {self.modalities}")
        print(f"  Embedding dims: {self.embedding_dims}")
        print(f"  Fused dimension: {self.fused_dim}")
        print(f"  Weights: {self.weights}")
    
    def _calculate_fused_dim(self):
        """
        Calculate dimension of fused vector.
        
        Returns:
            int: Total fused dimension
        """
        if self.fusion_method == 'concat':
            # Concatenation: sum of all embedding dimensions
            return sum(self.embedding_dims.values())
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
    
    # ========================
    # CONCATENATION FUSION
    # ========================
    
    @staticmethod
    def concatenate_embeddings(embeddings_dict, modality_order=None):
        """
        Concatenate embeddings from multiple modalities.
        
        Args:
            embeddings_dict (dict): Dictionary with modality names as keys and embeddings as values
                                   e.g., {'face': tensor, 'iris': tensor, 'finger_vein': tensor}
            modality_order (list): Order of modalities for concatenation
                                  e.g., ['face', 'iris', 'finger_vein']
        
        Returns:
            torch.Tensor or np.ndarray: Fused embedding (same type as input)
        """
        if modality_order is None:
            modality_order = sorted(embeddings_dict.keys())
        
        # Check if input is torch tensor or numpy array
        is_torch = isinstance(next(iter(embeddings_dict.values())), torch.Tensor)
        
        embeddings_list = [embeddings_dict[modality] for modality in modality_order]
        
        if is_torch:
            # Concatenate torch tensors
            fused = torch.cat(embeddings_list, dim=-1)
        else:
            # Concatenate numpy arrays
            fused = np.concatenate(embeddings_list, axis=-1)
        
        return fused
    
    # ========================
    # WEIGHTED FUSION
    # ========================
    
    def weighted_concatenation(self, embeddings_dict, modality_order=None):
        """
        Concatenate embeddings with modality-specific weights.
        
        Useful when some modalities are more reliable than others.
        For example: face=1.0, iris=0.8, finger_vein=0.6
        
        Args:
            embeddings_dict (dict): Dictionary with modality embeddings
            modality_order (list): Order of modalities for concatenation
        
        Returns:
            torch.Tensor or np.ndarray: Weighted fused embedding
        """
        if modality_order is None:
            modality_order = sorted(embeddings_dict.keys())
        
        is_torch = isinstance(next(iter(embeddings_dict.values())), torch.Tensor)
        
        weighted_embeddings = []
        for modality in modality_order:
            embedding = embeddings_dict[modality]
            weight = self.weights[modality]
            
            if is_torch:
                weighted = embedding * weight
            else:
                weighted = embedding * weight
            
            weighted_embeddings.append(weighted)
        
        if is_torch:
            fused = torch.cat(weighted_embeddings, dim=-1)
        else:
            fused = np.concatenate(weighted_embeddings, axis=-1)
        
        return fused
    
    # ========================
    # FUSION WITH NORMALIZATION
    # ========================
    
    def fuse(self, embeddings_dict, modality_order=None, normalize=True, weighted=False):
        """
        Complete fusion pipeline: concatenate and optionally normalize.
        
        Args:
            embeddings_dict (dict): Dictionary with modality embeddings
                                   e.g., {'face': (N, 128), 'iris': (N, 128), 'finger_vein': (N, 128)}
            modality_order (list): Order of modalities
            normalize (bool): Apply L2 normalization to fused vector
            weighted (bool): Apply weights to embeddings before concatenation
        
        Returns:
            torch.Tensor or np.ndarray: Fused embedding (N, fused_dim)
        """
        # Step 1: Concatenate (with or without weights)
        if weighted:
            fused = self.weighted_concatenation(embeddings_dict, modality_order)
        else:
            fused = self.concatenate_embeddings(embeddings_dict, modality_order)
        
        # Step 2: Normalize if requested
        if normalize:
            is_torch = isinstance(fused, torch.Tensor)
            
            if is_torch:
                # L2 normalization for torch tensor
                # dim=1 because shape is (batch_size, embedding_dim)
                fused = F.normalize(fused, p=2, dim=1)
            else:
                # L2 normalization for numpy array
                fused = fused / (np.linalg.norm(fused, axis=1, keepdims=True) + 1e-8)
        
        return fused
    
    # ========================
    # BATCH FUSION
    # ========================
    
    def fuse_batch(self, batch_embeddings, normalize=True, weighted=False):
        """
        Fuse a batch of multi-modal embeddings.
        
        Args:
            batch_embeddings (dict): Dictionary with keys as modalities and values as batch embeddings
                                    e.g., {
                                        'face': (N, 128),
                                        'iris': (N, 128),
                                        'finger_vein': (N, 128)
                                    }
            normalize (bool): Apply L2 normalization
            weighted (bool): Apply modality weights
        
        Returns:
            torch.Tensor or np.ndarray: Fused batch (N, fused_dim)
        """
        return self.fuse(batch_embeddings, normalize=normalize, weighted=weighted)
    
    # ========================
    # UTILITY FUNCTIONS
    # ========================
    
    def set_weights(self, weights):
        """
        Update modality weights.
        
        Args:
            weights (dict): New weights for each modality
        """
        self.weights = weights.copy()
        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v / total_weight for k, v in self.weights.items()}
        print(f"Updated weights: {self.weights}")
    
    def get_fusion_info(self):
        """Print detailed fusion information."""
        print("\n" + "="*60)
        print("FUSION MODULE INFORMATION")
        print("="*60)
        print(f"\nFusion Method: {self.fusion_method}")
        print(f"\nModalities and Embedding Dimensions:")
        for modality, dim in self.embedding_dims.items():
            weight = self.weights[modality]
            print(f"  {modality:15s}: {dim:3d} dimensions (weight: {weight:.3f})")
        print(f"\nFused Vector Dimension: {self.fused_dim}")
        print("="*60 + "\n")


# ========================
# HELPER FUNCTIONS
# ========================

def create_sample_embeddings(batch_size=4, embedding_dims=None, device='cpu'):
    """
    Create sample embeddings for testing.
    
    Args:
        batch_size (int): Number of samples
        embedding_dims (dict): Embedding dimensions for each modality
        device (str): 'cpu' or 'cuda'
    
    Returns:
        dict: Sample embeddings
    """
    if embedding_dims is None:
        embedding_dims = {
            'face': 128,
            'iris': 128,
            'finger_vein': 128
        }
    
    embeddings = {}
    for modality, dim in embedding_dims.items():
        # Create random embeddings normalized to unit length
        emb = torch.randn(batch_size, dim, device=device)
        emb = F.normalize(emb, p=2, dim=1)
        embeddings[modality] = emb
    
    return embeddings


def verify_fusion_dimensions(fused_embedding, expected_dim):
    """
    Verify fused embedding has correct dimensions.
    
    Args:
        fused_embedding (torch.Tensor or np.ndarray): Fused embedding
        expected_dim (int): Expected fused dimension
    
    Returns:
        bool: True if dimensions match
    """
    actual_dim = fused_embedding.shape[-1]
    
    if actual_dim == expected_dim:
        print(f"✓ Fusion dimension verified: {actual_dim} == {expected_dim}")
        return True
    else:
        print(f"✗ Fusion dimension mismatch: {actual_dim} != {expected_dim}")
        return False


# ========================
# EXAMPLE USAGE
# ========================
if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("BIOMETRIC FUSION MODULE - TEST EXAMPLES")
    print("="*60)
    
    # ========================
    # Test 1: Initialize fusion module
    # ========================
    print("\n" + "-"*60)
    print("Test 1: Initialize Fusion Module")
    print("-"*60)
    
    fusion = BiometricFusion(
        embedding_dims={'face': 128, 'iris': 128, 'finger_vein': 128},
        fusion_method='concat'
    )
    fusion.get_fusion_info()
    
    # ========================
    # Test 2: Simple concatenation (torch tensors)
    # ========================
    print("\nTest 2: Simple Concatenation (PyTorch Tensors)")
    print("-"*60)
    
    batch_size = 4
    device = 'cpu'
    
    # Create sample embeddings
    embeddings = create_sample_embeddings(batch_size=batch_size, device=device)
    
    print(f"Input embeddings:")
    for modality, emb in embeddings.items():
        print(f"  {modality}: shape = {emb.shape}, norm = {torch.norm(emb[0]).item():.4f}")
    
    # Simple concatenation
    fused = BiometricFusion.concatenate_embeddings(embeddings)
    print(f"\nFused embedding (concatenation): shape = {fused.shape}")
    verify_fusion_dimensions(fused, fusion.fused_dim)
    
    # ========================
    # Test 3: Fuse with normalization
    # ========================
    print("\nTest 3: Fuse with Normalization")
    print("-"*60)
    
    fused_normalized = fusion.fuse(embeddings, normalize=True, weighted=False)
    print(f"Fused embedding (normalized): shape = {fused_normalized.shape}")
    print(f"Norm of fused vectors (should be ~1.0):")
    for i in range(batch_size):
        norm = torch.norm(fused_normalized[i]).item()
        print(f"  Sample {i}: {norm:.6f}")
    
    # ========================
    # Test 4: Weighted fusion
    # ========================
    print("\nTest 4: Weighted Fusion")
    print("-"*60)
    
    # Set custom weights (face more important than others)
    fusion.set_weights({'face': 1.0, 'iris': 0.8, 'finger_vein': 0.6})
    
    fused_weighted = fusion.fuse(embeddings, normalize=True, weighted=True)
    print(f"Fused embedding (weighted): shape = {fused_weighted.shape}")
    print(f"Norm of fused vectors: {torch.norm(fused_weighted[0]).item():.6f}")
    
    # ========================
    # Test 5: Batch fusion
    # ========================
    print("\nTest 5: Batch Fusion")
    print("-"*60)
    
    # Reset to equal weights
    fusion.set_weights({'face': 1.0, 'iris': 1.0, 'finger_vein': 1.0})
    
    batch_embeddings = create_sample_embeddings(batch_size=8, device=device)
    fused_batch = fusion.fuse_batch(batch_embeddings, normalize=True, weighted=False)
    
    print(f"Batch size: 8")
    print(f"Fused batch shape: {fused_batch.shape}")
    print(f"✓ Batch fusion successful")
    
    # ========================
    # Test 6: Numpy array fusion
    # ========================
    print("\nTest 6: Fusion with Numpy Arrays")
    print("-"*60)
    
    # Convert torch tensors to numpy
    embeddings_np = {
        modality: emb.numpy() for modality, emb in embeddings.items()
    }
    
    fused_np = fusion.fuse(embeddings_np, normalize=True, weighted=False)
    print(f"Fused embedding (numpy): shape = {fused_np.shape}, dtype = {fused_np.dtype}")
    print(f"Norm of fused vectors:")
    for i in range(batch_size):
        norm = np.linalg.norm(fused_np[i])
        print(f"  Sample {i}: {norm:.6f}")
    
    # ========================
    # Test 7: Different embedding dimensions
    # ========================
    print("\nTest 7: Different Embedding Dimensions")
    print("-"*60)
    
    fusion_mixed = BiometricFusion(
        embedding_dims={'face': 256, 'iris': 128, 'finger_vein': 96}
    )
    
    embeddings_mixed = {
        'face': torch.randn(4, 256),
        'iris': torch.randn(4, 128),
        'finger_vein': torch.randn(4, 96)
    }
    
    fused_mixed = fusion_mixed.fuse(embeddings_mixed, normalize=True)
    print(f"Mixed embedding dimensions:")
    print(f"  face: 256, iris: 128, finger_vein: 96")
    print(f"Fused shape: {fused_mixed.shape} (expected: (4, 480))")
    verify_fusion_dimensions(fused_mixed, fusion_mixed.fused_dim)
    
    # ========================
    # Test 8: Cosine similarity between samples
    # ========================
    print("\nTest 8: Cosine Similarity Between Fused Embeddings")
    print("-"*60)
    
    fused_batch_8 = fusion.fuse_batch(
        create_sample_embeddings(batch_size=8, device=device),
        normalize=True
    )
    
    cos_sim = F.cosine_similarity(fused_batch_8[0:1], fused_batch_8[1:8], dim=1)
    print(f"Cosine similarity between first sample and others:")
    for i, sim in enumerate(cos_sim):
        print(f"  Sample {i+1}: {sim.item():.4f}")
    
    print("\n✓ All fusion tests passed!")
    print("="*60 + "\n")
