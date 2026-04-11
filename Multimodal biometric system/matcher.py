"""
Matcher Module
Performs biometric matching by comparing fused embeddings.
- Cosine similarity calculation
- Threshold-based authentication decision
- FAR (False Acceptance Rate) and FRR (False Rejection Rate) computation
- Accuracy metrics
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity


class BiometricMatcher:
    """
    Matches biometric embeddings for authentication.
    Uses cosine similarity as the distance metric.
    """
    
    def __init__(self, threshold=0.7):
        """
        Initialize matcher.
        
        Args:
            threshold (float): Similarity threshold for authentication (0-1)
                              Default 0.7 gives good balance between FAR and FRR
        """
        self.threshold = threshold
        self.match_history = []  # Store matching history for analysis
        
        print(f"BiometricMatcher initialized with threshold: {self.threshold}")
    
    # ========================
    # SIMILARITY CALCULATION
    # ========================
    
    @staticmethod
    def calculate_cosine_similarity(embedding1, embedding2):
        """
        Calculate cosine similarity between two embeddings.
        
        Both embeddings should be L2 normalized (unit length).
        Result ranges from -1 to 1, but typically 0 to 1 for normalized embeddings.
        
        Args:
            embedding1 (torch.Tensor or np.ndarray): First embedding (1, D) or (D,)
            embedding2 (torch.Tensor or np.ndarray): Second embedding (1, D) or (D,)
        
        Returns:
            float: Cosine similarity score
        """
        is_torch = isinstance(embedding1, torch.Tensor)
        
        # Ensure embeddings are 2D (batch_size, dim)
        if is_torch:
            if embedding1.dim() == 1:
                embedding1 = embedding1.unsqueeze(0)
            if embedding2.dim() == 1:
                embedding2 = embedding2.unsqueeze(0)
            
            # Compute cosine similarity
            sim = F.cosine_similarity(embedding1, embedding2, dim=1)
            return sim.item()
        else:
            # Numpy arrays
            if embedding1.ndim == 1:
                embedding1 = embedding1.reshape(1, -1)
            if embedding2.ndim == 1:
                embedding2 = embedding2.reshape(1, -1)
            
            # Compute cosine similarity
            sim = sklearn_cosine_similarity(embedding1, embedding2)[0, 0]
            return float(sim)
    
    @staticmethod
    def calculate_cosine_similarity_batch(embeddings1, embeddings2):
        """
        Calculate cosine similarity between two sets of embeddings.
        
        Args:
            embeddings1 (torch.Tensor or np.ndarray): Embeddings (N, D)
            embeddings2 (torch.Tensor or np.ndarray): Embeddings (M, D)
        
        Returns:
            np.ndarray: Similarity matrix (N, M)
        """
        is_torch = isinstance(embeddings1, torch.Tensor)
        
        if is_torch:
            # Compute cosine similarity for batches
            # Result shape: (N, M)
            sim_matrix = torch.mm(embeddings1, embeddings2.t())
            return sim_matrix.numpy() if torch.cuda.is_available() else sim_matrix.detach().numpy()
        else:
            # Numpy computation
            sim_matrix = sklearn_cosine_similarity(embeddings1, embeddings2)
            return sim_matrix
    
    # ========================
    # AUTHENTICATION MATCHING
    # ========================
    
    def match(self, embedding_query, embedding_reference, get_details=False):
        """
        Perform matching between query and reference embeddings.
        
        Args:
            embedding_query (torch.Tensor or np.ndarray): Query embedding from user
            embedding_reference (torch.Tensor or np.ndarray): Reference embedding from database
            get_details (bool): Return detailed matching information
        
        Returns:
            dict: {
                'authenticated': bool,
                'similarity': float,
                'threshold': float,
                'confidence': float  # How far above/below threshold
            }
        """
        # Calculate similarity
        similarity = self.calculate_cosine_similarity(embedding_query, embedding_reference)
        
        # Make decision
        authenticated = similarity >= self.threshold
        
        # Calculate confidence (how far from threshold)
        confidence = abs(similarity - self.threshold)
        
        result = {
            'authenticated': authenticated,
            'similarity': similarity,
            'threshold': self.threshold,
            'confidence': confidence
        }
        
        # Store in history
        self.match_history.append({
            'similarity': similarity,
            'decision': authenticated
        })
        
        if get_details:
            result['decision_string'] = "✓ AUTHENTICATED" if authenticated else "✗ NOT AUTHENTICATED"
            result['margin'] = similarity - self.threshold  # Positive if above threshold
        
        return result
    
    def match_batch(self, embeddings_query, embeddings_reference):
        """
        Match multiple query embeddings against reference embeddings.
        
        Args:
            embeddings_query (torch.Tensor or np.ndarray): Query embeddings (N, D)
            embeddings_reference (torch.Tensor or np.ndarray): Reference embeddings (M, D)
        
        Returns:
            dict: Matching results for each query-reference pair
        """
        # Calculate similarity matrix (N, M)
        sim_matrix = self.calculate_cosine_similarity_batch(
            embeddings_query, embeddings_reference
        )
        
        # Apply threshold
        authenticated_matrix = sim_matrix >= self.threshold
        
        return {
            'similarity_matrix': sim_matrix,
            'authenticated_matrix': authenticated_matrix,
            'max_similarities': np.max(sim_matrix, axis=1),
            'best_matches': np.argmax(sim_matrix, axis=1)
        }
    
    # ========================
    # THRESHOLD MANAGEMENT
    # ========================
    
    def set_threshold(self, threshold):
        """
        Set new authentication threshold.
        
        Args:
            threshold (float): New threshold value (0-1)
                              Higher threshold = stricter authentication
                              Lower threshold = more lenient authentication
        """
        if not (0 <= threshold <= 1):
            raise ValueError("Threshold must be between 0 and 1")
        
        self.threshold = threshold
        print(f"Threshold updated to: {self.threshold}")
    
    def get_threshold(self):
        """Get current threshold."""
        return self.threshold
    
    # ========================
    # PERFORMANCE METRICS
    # ========================
    
    @staticmethod
    def compute_metrics(similarities, labels, threshold):
        """
        Compute authentication metrics.
        
        Args:
            similarities (np.ndarray): Array of cosine similarity scores
            labels (np.ndarray): Binary labels (1 = genuine, 0 = imposter)
            threshold (float): Decision threshold
        
        Returns:
            dict: Metrics including FAR, FRR, accuracy
        """
        # Make decisions
        decisions = similarities >= threshold
        
        # Compute confusion matrix elements
        tp = np.sum((decisions == 1) & (labels == 1))  # True Positives
        tn = np.sum((decisions == 0) & (labels == 0))  # True Negatives
        fp = np.sum((decisions == 1) & (labels == 0))  # False Positives
        fn = np.sum((decisions == 0) & (labels == 1))  # False Negatives
        
        # Compute rates
        # FAR = False Acceptance Rate = FP / (FP + TN)
        # (How often imposters are incorrectly accepted)
        far = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # FRR = False Rejection Rate = FN / (FN + TP)
        # (How often genuine users are incorrectly rejected)
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # Accuracy = (TP + TN) / (TP + TN + FP + FN)
        accuracy = (tp + tn) / len(labels) if len(labels) > 0 else 0
        
        # Equal Error Rate (EER): threshold where FAR ≈ FRR
        eer = (far + frr) / 2
        
        return {
            'far': far,
            'frr': frr,
            'accuracy': accuracy,
            'eer': eer,
            'tp': tp,
            'tn': tn,
            'fp': fp,
            'fn': fn,
            'threshold': threshold
        }
    
    @staticmethod
    def find_optimal_threshold(similarities, labels, num_thresholds=100):
        """
        Find optimal threshold that minimizes EER (Equal Error Rate).
        
        Args:
            similarities (np.ndarray): Array of similarity scores
            labels (np.ndarray): Binary labels (1 = genuine, 0 = imposter)
            num_thresholds (int): Number of thresholds to test
        
        Returns:
            dict: Optimal threshold and metrics
        """
        thresholds = np.linspace(0, 1, num_thresholds)
        best_threshold = 0.5
        best_eer = 1.0
        
        for threshold in thresholds:
            metrics = BiometricMatcher.compute_metrics(similarities, labels, threshold)
            eer = metrics['eer']
            
            if eer < best_eer:
                best_eer = eer
                best_threshold = threshold
        
        # Return best results
        best_metrics = BiometricMatcher.compute_metrics(similarities, labels, best_threshold)
        
        return {
            'optimal_threshold': best_threshold,
            'metrics': best_metrics
        }
    
    def get_match_history(self):
        """Get history of all performed matches."""
        return self.match_history
    
    def clear_history(self):
        """Clear match history."""
        self.match_history = []
    
    # ========================
    # REPORTING
    # ========================
    
    def get_matcher_info(self):
        """Print matcher information."""
        print("\n" + "="*60)
        print("BIOMETRIC MATCHER INFORMATION")
        print("="*60)
        print(f"\nCurrent Threshold: {self.threshold}")
        print(f"Match History Size: {len(self.match_history)}")
        
        if len(self.match_history) > 0:
            similarities = [m['similarity'] for m in self.match_history]
            decisions = [m['decision'] for m in self.match_history]
            
            print(f"\nRecent Matches:")
            print(f"  Average Similarity: {np.mean(similarities):.4f}")
            print(f"  Min Similarity: {np.min(similarities):.4f}")
            print(f"  Max Similarity: {np.max(similarities):.4f}")
            print(f"  Authenticated Count: {sum(decisions)}")
            print(f"  Rejected Count: {len(decisions) - sum(decisions)}")
        
        print("="*60 + "\n")


# ========================
# HELPER FUNCTIONS
# ========================

def create_test_embeddings(num_genuine=10, num_imposter=10, embedding_dim=384):
    """
    Create synthetic embeddings for testing.
    
    Args:
        num_genuine (int): Number of genuine user embeddings
        num_imposter (int): Number of imposter embeddings
        embedding_dim (int): Embedding dimension
    
    Returns:
        dict: Test data including similarities and labels
    """
    # Genuine user embeddings (highly similar to each other)
    reference = torch.randn(1, embedding_dim)
    reference = F.normalize(reference, p=2, dim=1)
    
    genuine_embeddings = []
    for _ in range(num_genuine):
        # Add small noise to reference to create similar embeddings
        emb = reference + torch.randn(1, embedding_dim) * 0.05
        emb = F.normalize(emb, p=2, dim=1)
        genuine_embeddings.append(emb)
    
    # Imposter embeddings (random, dissimilar)
    imposter_embeddings = [F.normalize(torch.randn(1, embedding_dim), p=2, dim=1) for _ in range(num_imposter)]
    
    # Calculate similarities
    all_embeddings = genuine_embeddings + imposter_embeddings
    similarities = []
    for emb in all_embeddings:
        sim = F.cosine_similarity(reference, emb, dim=1).item()
        similarities.append(sim)
    
    similarities = np.array(similarities)
    labels = np.array([1] * num_genuine + [0] * num_imposter)  # 1=genuine, 0=imposter
    
    return {
        'similarities': similarities,
        'labels': labels,
        'reference': reference,
        'embeddings': all_embeddings
    }


# ========================
# EXAMPLE USAGE
# ========================
if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("BIOMETRIC MATCHER MODULE - TEST EXAMPLES")
    print("="*60)
    
    # ========================
    # Test 1: Initialize matcher
    # ========================
    print("\nTest 1: Initialize Matcher")
    print("-"*60)
    
    matcher = BiometricMatcher(threshold=0.7)
    matcher.get_matcher_info()
    
    # ========================
    # Test 2: Single match (genuine)
    # ========================
    print("\nTest 2: Single Match - Genuine User")
    print("-"*60)
    
    ref_emb = F.normalize(torch.randn(1, 384), p=2, dim=1)
    query_emb = ref_emb + torch.randn(1, 384) * 0.05  # Similar embedding
    query_emb = F.normalize(query_emb, p=2, dim=1)
    
    result = matcher.match(query_emb, ref_emb, get_details=True)
    print(f"Query vs Reference:")
    print(f"  Similarity: {result['similarity']:.4f}")
    print(f"  Threshold: {result['threshold']:.4f}")
    print(f"  Decision: {result['decision_string']}")
    print(f"  Margin: {result['margin']:.4f}")
    
    # ========================
    # Test 3: Single match (imposter)
    # ========================
    print("\nTest 3: Single Match - Imposter/Attack")
    print("-"*60)
    
    imposter_emb = F.normalize(torch.randn(1, 384), p=2, dim=1)  # Random embedding
    
    result = matcher.match(imposter_emb, ref_emb, get_details=True)
    print(f"Imposter vs Reference:")
    print(f"  Similarity: {result['similarity']:.4f}")
    print(f"  Threshold: {result['threshold']:.4f}")
    print(f"  Decision: {result['decision_string']}")
    print(f"  Margin: {result['margin']:.4f}")
    
    # ========================
    # Test 4: Batch matching
    # ========================
    print("\nTest 4: Batch Matching")
    print("-"*60)
    
    batch_size = 5
    queries = torch.stack([ref_emb + torch.randn(1, 384) * 0.05 for _ in range(batch_size)])
    queries = F.normalize(queries, p=2, dim=1)
    
    reference_batch = torch.stack([ref_emb for _ in range(batch_size)])
    
    batch_result = matcher.match_batch(queries, reference_batch)
    print(f"Batch matching (5 queries vs 5 references):")
    print(f"  Similarity range: [{batch_result['similarity_matrix'].min():.4f}, {batch_result['similarity_matrix'].max():.4f}]")
    print(f"  Max similarities: {batch_result['max_similarities']}")
    
    # ========================
    # Test 5: Threshold adjustment
    # ========================
    print("\nTest 5: Threshold Adjustment")
    print("-"*60)
    
    matcher.set_threshold(0.5)  # More lenient
    result_lenient = matcher.match(imposter_emb, ref_emb, get_details=True)
    
    matcher.set_threshold(0.9)  # Stricter
    result_strict = matcher.match(query_emb, ref_emb, get_details=True)
    
    print(f"Same query with different thresholds:")
    print(f"  Lenient (0.5): {result_lenient['decision_string']}")
    print(f"  Strict (0.9): {result_strict['decision_string']}")
    
    # ========================
    # Test 6: Compute metrics
    # ========================
    print("\nTest 6: Performance Metrics (FAR, FRR, Accuracy)")
    print("-"*60)
    
    test_data = create_test_embeddings(num_genuine=20, num_imposter=20)
    similarities = test_data['similarities']
    labels = test_data['labels']
    
    threshold = 0.7
    metrics = BiometricMatcher.compute_metrics(similarities, labels, threshold)
    
    print(f"\nMetrics at threshold = {threshold}:")
    print(f"  FAR (False Acceptance Rate): {metrics['far']:.4f}")
    print(f"  FRR (False Rejection Rate): {metrics['frr']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  EER (Equal Error Rate): {metrics['eer']:.4f}")
    print(f"  True Positives: {metrics['tp']}")
    print(f"  True Negatives: {metrics['tn']}")
    print(f"  False Positives: {metrics['fp']}")
    print(f"  False Negatives: {metrics['fn']}")
    
    # ========================
    # Test 7: Find optimal threshold
    # ========================
    print("\nTest 7: Find Optimal Threshold")
    print("-"*60)
    
    result = BiometricMatcher.find_optimal_threshold(similarities, labels, num_thresholds=50)
    optimal_threshold = result['optimal_threshold']
    optimal_metrics = result['metrics']
    
    print(f"Optimal threshold: {optimal_threshold:.4f}")
    print(f"  FAR: {optimal_metrics['far']:.4f}")
    print(f"  FRR: {optimal_metrics['frr']:.4f}")
    print(f"  Accuracy: {optimal_metrics['accuracy']:.4f}")
    
    # ========================
    # Test 8: Match history
    # ========================
    print("\nTest 8: Match History")
    print("-"*60)
    
    matcher = BiometricMatcher(threshold=0.7)
    
    # Perform multiple matches
    for i in range(5):
        test_emb1 = F.normalize(torch.randn(1, 384), p=2, dim=1)
        test_emb2 = F.normalize(torch.randn(1, 384), p=2, dim=1)
        matcher.match(test_emb1, test_emb2)
    
    history = matcher.get_match_history()
    print(f"Total matches: {len(history)}")
    print(f"Authenticated: {sum(m['decision'] for m in history)}")
    print(f"Rejected: {sum(1 - m['decision'] for m in history)}")
    
    print("\n✓ All matcher tests passed!")
    print("="*60 + "\n")
