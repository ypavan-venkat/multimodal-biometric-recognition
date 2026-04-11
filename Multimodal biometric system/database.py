"""
Database Module for Biometric System
Manages user enrollment and retrieval of biometric embeddings.
- Register users with their fused embeddings
- Store embeddings locally using NumPy (.npy) format
- Load and retrieve user embeddings
- Perform 1-to-N matching (match against all enrolled users)
"""

import os
import numpy as np
import json
from pathlib import Path
from datetime import datetime
import torch
import torch.nn.functional as F
from sklearn.metrics.pairwise import cosine_similarity


class BiometricDatabase:
    """
    Database for storing and managing biometric embeddings.
    Each user gets a unique folder with their embedding and metadata.
    """
    
    def __init__(self, database_path="database"):
        """
        Initialize biometric database.
        
        Args:
            database_path (str): Root path for database storage
        """
        self.database_path = Path(database_path)
        self.database_path.mkdir(exist_ok=True)
        
        # Metadata file (JSON) to track all users
        self.metadata_file = self.database_path / "metadata.json"
        
        # Load existing metadata or create new
        self.metadata = self._load_metadata()
        
        print(f"BiometricDatabase initialized at: {self.database_path}")
        print(f"Enrolled users: {len(self.metadata)}")
    
    # ========================
    # METADATA MANAGEMENT
    # ========================
    
    def _load_metadata(self):
        """
        Load metadata file containing user information.
        
        Returns:
            dict: Metadata with user_id as keys
        """
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Warning: Could not load metadata: {e}")
                return {}
        else:
            return {}
    
    def _save_metadata(self):
        """Save metadata file."""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2)
        except Exception as e:
            print(f"Error saving metadata: {e}")
    
    # ========================
    # USER REGISTRATION
    # ========================
    
    def register_user(self, user_id, fused_embedding, user_name=None, metadata_dict=None):
        """
        Register a new user with their fused embedding.
        
        Args:
            user_id (str): Unique user identifier (e.g., "user_001")
            fused_embedding (torch.Tensor or np.ndarray): Fused embedding (1, D) or (D,)
            user_name (str): Optional user display name
            metadata_dict (dict): Additional metadata to store
        
        Returns:
            dict: Registration result {success: bool, message: str}
        """
        try:
            # Create user folder
            user_folder = self.database_path / user_id
            user_folder.mkdir(exist_ok=True)
            
            # Convert to numpy if torch tensor
            if isinstance(fused_embedding, torch.Tensor):
                embedding_np = fused_embedding.detach().cpu().numpy()
            else:
                embedding_np = fused_embedding
            
            # Ensure 1D array
            if embedding_np.ndim > 1:
                embedding_np = embedding_np.flatten()
            
            # Save embedding
            embedding_path = user_folder / "embedding.npy"
            np.save(embedding_path, embedding_np)
            
            # Update metadata
            self.metadata[user_id] = {
                'user_id': user_id,
                'user_name': user_name or user_id,
                'registered_date': datetime.now().isoformat(),
                'embedding_dim': int(embedding_np.shape[0]),
                'embedding_path': str(embedding_path),
                'metadata': metadata_dict or {}
            }
            
            # Save metadata
            self._save_metadata()
            
            return {
                'success': True,
                'message': f"User '{user_id}' registered successfully",
                'user_folder': str(user_folder)
            }
        
        except Exception as e:
            return {
                'success': False,
                'message': f"Error registering user: {e}"
            }
    
    def update_user(self, user_id, fused_embedding):
        """
        Update existing user's embedding (re-enrollment).
        
        Args:
            user_id (str): User to update
            fused_embedding (torch.Tensor or np.ndarray): New embedding
        
        Returns:
            dict: Update result
        """
        if user_id not in self.metadata:
            return {
                'success': False,
                'message': f"User '{user_id}' not found in database"
            }
        
        # Register again with same ID (overwrites old embedding)
        user_name = self.metadata[user_id].get('user_name', user_id)
        return self.register_user(user_id, fused_embedding, user_name=user_name)
    
    # ========================
    # USER RETRIEVAL
    # ========================
    
    def load_user(self, user_id):
        """
        Load embedding for a specific user.
        
        Args:
            user_id (str): User to load
        
        Returns:
            dict: {
                'user_id': str,
                'user_name': str,
                'embedding': np.ndarray,
                'registered_date': str,
                'found': bool
            }
        """
        if user_id not in self.metadata:
            return {
                'found': False,
                'message': f"User '{user_id}' not found in database"
            }
        
        try:
            user_info = self.metadata[user_id]
            embedding_path = user_info['embedding_path']
            
            # Load embedding
            embedding = np.load(embedding_path)
            
            return {
                'found': True,
                'user_id': user_id,
                'user_name': user_info.get('user_name', user_id),
                'embedding': embedding,
                'registered_date': user_info.get('registered_date'),
                'embedding_dim': user_info.get('embedding_dim')
            }
        
        except Exception as e:
            return {
                'found': False,
                'message': f"Error loading user '{user_id}': {e}"
            }
    
    def load_all_users(self):
        """
        Load all user embeddings from database.
        
        Returns:
            dict: {user_id: embedding, ...}
        """
        all_users = {}
        
        for user_id in self.metadata.keys():
            user_data = self.load_user(user_id)
            if user_data['found']:
                all_users[user_id] = user_data['embedding']
        
        return all_users
    
    def list_users(self):
        """
        List all enrolled users.
        
        Returns:
            list: List of user information dictionaries
        """
        users = []
        
        for user_id, info in self.metadata.items():
            users.append({
                'user_id': user_id,
                'user_name': info.get('user_name', user_id),
                'registered_date': info.get('registered_date'),
                'embedding_dim': info.get('embedding_dim')
            })
        
        return users
    
    # ========================
    # MATCHING & AUTHENTICATION
    # ========================
    
    def match_against_database(self, query_embedding, threshold=0.7, return_top_k=1):
        """
        Perform 1-to-N matching: compare query against all database users.
        
        Args:
            query_embedding (torch.Tensor or np.ndarray): Query embedding to match
            threshold (float): Minimum similarity for positive match
            return_top_k (int): Return top K matches
        
        Returns:
            dict: Matching results {
                'found': bool,
                'matches': list of {user_id, similarity, user_name},
                'best_match': {user_id, similarity, user_name},
                'total_compared': int
            }
        """
        # Convert to numpy if needed
        if isinstance(query_embedding, torch.Tensor):
            query_embedding = query_embedding.detach().cpu().numpy()
        
        # Flatten if needed
        if query_embedding.ndim > 1:
            query_embedding = query_embedding.flatten()
        
        # Load all users
        all_users = self.load_all_users()
        
        if not all_users:
            return {
                'found': False,
                'message': "No users in database",
                'matches': [],
                'total_compared': 0
            }
        
        # Calculate similarities
        similarities = {}
        for user_id, embedding in all_users.items():
            # Ensure embeddings are numpy arrays
            if isinstance(embedding, torch.Tensor):
                embedding = embedding.numpy()
            
            # Reshape for cosine_similarity
            query_reshaped = query_embedding.reshape(1, -1)
            embedding_reshaped = embedding.reshape(1, -1)
            
            # Compute cosine similarity
            sim = cosine_similarity(query_reshaped, embedding_reshaped)[0, 0]
            similarities[user_id] = float(sim)
        
        # Sort by similarity (descending)
        sorted_users = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
        
        # Filter by threshold and get top K
        matches = []
        for user_id, similarity in sorted_users[:return_top_k]:
            if similarity >= threshold:
                user_info = self.metadata[user_id]
                matches.append({
                    'user_id': user_id,
                    'user_name': user_info.get('user_name', user_id),
                    'similarity': round(similarity, 4),
                    'registered_date': user_info.get('registered_date')
                })
        
        # Best match
        if sorted_users:
            best_user_id, best_similarity = sorted_users[0]
            user_info = self.metadata[best_user_id]
            best_match = {
                'user_id': best_user_id,
                'user_name': user_info.get('user_name', best_user_id),
                'similarity': round(best_similarity, 4),
                'registered_date': user_info.get('registered_date'),
                'above_threshold': best_similarity >= threshold
            }
        else:
            best_match = None
        
        return {
            'found': len(matches) > 0,
            'matches': matches,
            'best_match': best_match,
            'all_similarities': {uid: round(sim, 4) for uid, sim in sorted_users},
            'total_compared': len(all_users),
            'threshold': threshold
        }
    
    # ========================
    # DATABASE MANAGEMENT
    # ========================
    
    def delete_user(self, user_id):
        """
        Delete a user from database.
        
        Args:
            user_id (str): User to delete
        
        Returns:
            dict: Deletion result
        """
        if user_id not in self.metadata:
            return {
                'success': False,
                'message': f"User '{user_id}' not found"
            }
        
        try:
            import shutil
            
            # Delete user folder
            user_folder = self.database_path / user_id
            if user_folder.exists():
                shutil.rmtree(user_folder)
            
            # Remove from metadata
            del self.metadata[user_id]
            self._save_metadata()
            
            return {
                'success': True,
                'message': f"User '{user_id}' deleted successfully"
            }
        
        except Exception as e:
            return {
                'success': False,
                'message': f"Error deleting user: {e}"
            }
    
    def clear_database(self):
        """
        Delete all users from database (WARNING: irreversible).
        
        Returns:
            dict: Clear result
        """
        try:
            # Confirm deletion by checking metadata
            if not self.metadata:
                return {
                    'success': True,
                    'message': "Database already empty"
                }
            
            # Delete all user folders
            for user_id in list(self.metadata.keys()):
                self.delete_user(user_id)
            
            return {
                'success': True,
                'message': "Database cleared successfully"
            }
        
        except Exception as e:
            return {
                'success': False,
                'message': f"Error clearing database: {e}"
            }
    
    # ========================
    # DATABASE STATISTICS
    # ========================
    
    def get_database_info(self):
        """Get detailed database information."""
        print("\n" + "="*60)
        print("BIOMETRIC DATABASE INFORMATION")
        print("="*60)
        
        print(f"\nDatabase Location: {self.database_path}")
        print(f"Total Enrolled Users: {len(self.metadata)}")
        
        if self.metadata:
            print("\nEnrolled Users:")
            for user_id, info in self.metadata.items():
                user_name = info.get('user_name', user_id)
                emb_dim = info.get('embedding_dim', 'N/A')
                print(f"  • {user_id:15s} ({user_name:20s}) - Dim: {emb_dim}")
            
            # Calculate total storage
            total_size = 0
            for user_id in self.metadata.keys():
                user_folder = self.database_path / user_id
                if user_folder.exists():
                    for file in user_folder.rglob('*'):
                        if file.is_file():
                            total_size += file.stat().st_size
            
            size_mb = total_size / (1024 * 1024)
            print(f"\nTotal Storage Used: {size_mb:.2f} MB")
        
        print("="*60 + "\n")


# ========================
# HELPER FUNCTIONS
# ========================

def create_sample_database():
    """
    Create sample database with test users for demonstration.
    
    Returns:
        BiometricDatabase: Database with sample data
    """
    db = BiometricDatabase(database_path="database")
    
    # Create test embeddings
    for i in range(1, 4):
        user_id = f"user_{i:03d}"
        user_name = f"Test User {i}"
        
        # Create random embedding (normalized)
        embedding = np.random.randn(384)
        embedding = embedding / np.linalg.norm(embedding)
        
        db.register_user(user_id, embedding, user_name=user_name)
    
    return db


# ========================
# EXAMPLE USAGE
# ========================
if __name__ == "__main__":
    
    print("\n" + "="*60)
    print("BIOMETRIC DATABASE MODULE - TEST EXAMPLES")
    print("="*60)
    
    # ========================
    # Test 1: Initialize database
    # ========================
    print("\nTest 1: Initialize Database")
    print("-"*60)
    
    db = BiometricDatabase(database_path="database")
    
    # ========================
    # Test 2: Register users
    # ========================
    print("\nTest 2: Register Users")
    print("-"*60)
    
    # Create sample embeddings (normalized)
    embedding1 = np.random.randn(384)
    embedding1 = embedding1 / np.linalg.norm(embedding1)
    
    embedding2 = np.random.randn(384)
    embedding2 = embedding2 / np.linalg.norm(embedding2)
    
    embedding3 = np.random.randn(384)
    embedding3 = embedding3 / np.linalg.norm(embedding3)
    
    # Register users
    result1 = db.register_user("user_001", embedding1, user_name="Alice")
    print(f"User 1 Registration: {result1['message']}")
    
    result2 = db.register_user("user_002", embedding2, user_name="Bob")
    print(f"User 2 Registration: {result2['message']}")
    
    result3 = db.register_user("user_003", embedding3, user_name="Charlie")
    print(f"User 3 Registration: {result3['message']}")
    
    # ========================
    # Test 3: List users
    # ========================
    print("\nTest 3: List All Users")
    print("-"*60)
    
    users = db.list_users()
    print(f"Total users in database: {len(users)}")
    for user in users:
        print(f"  • {user['user_id']}: {user['user_name']}")
    
    # ========================
    # Test 4: Load specific user
    # ========================
    print("\nTest 4: Load Specific User")
    print("-"*60)
    
    user_data = db.load_user("user_001")
    if user_data['found']:
        print(f"User: {user_data['user_name']}")
        print(f"Embedding dimension: {user_data['embedding_dim']}")
        print(f"Embedding shape: {user_data['embedding'].shape}")
        print(f"Registered: {user_data['registered_date']}")
    else:
        print(f"Error: {user_data['message']}")
    
    # ========================
    # Test 5: Load all users
    # ========================
    print("\nTest 5: Load All Users")
    print("-"*60)
    
    all_users = db.load_all_users()
    print(f"Loaded {len(all_users)} users")
    for user_id, embedding in all_users.items():
        print(f"  {user_id}: {embedding.shape}")
    
    # ========================
    # Test 6: 1-to-N Matching (genuine user)
    # ========================
    print("\nTest 6: Matching - Genuine User")
    print("-"*60)
    
    # Add slight noise to user_001's embedding (same person)
    query_embedding = embedding1 + np.random.randn(384) * 0.02
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    
    match_result = db.match_against_database(query_embedding, threshold=0.7)
    
    print(f"Query matched against {match_result['total_compared']} users")
    if match_result['found']:
        best = match_result['best_match']
        print(f"✓ Best Match: {best['user_name']} ({best['user_id']})")
        print(f"  Similarity: {best['similarity']:.4f}")
        print(f"  Above threshold: {best['above_threshold']}")
    else:
        print("✗ No matches found above threshold")
    
    print("\nAll similarities:")
    for user_id, sim in match_result['all_similarities'].items():
        print(f"  {user_id}: {sim:.4f}")
    
    # ========================
    # Test 7: 1-to-N Matching (imposter)
    # ========================
    print("\nTest 7: Matching - Imposter")
    print("-"*60)
    
    # Random query (different person)
    imposter_query = np.random.randn(384)
    imposter_query = imposter_query / np.linalg.norm(imposter_query)
    
    imposter_result = db.match_against_database(imposter_query, threshold=0.7)
    
    print(f"Query matched against {imposter_result['total_compared']} users")
    if imposter_result['found']:
        best = imposter_result['best_match']
        print(f"Best Match: {best['user_name']} ({best['user_id']})")
        print(f"Similarity: {best['similarity']:.4f}")
    else:
        print("✗ No matches found (as expected for imposter)")
    
    print("\nAll similarities:")
    for user_id, sim in imposter_result['all_similarities'].items():
        print(f"  {user_id}: {sim:.4f}")
    
    # ========================
    # Test 8: Update user
    # ========================
    print("\nTest 8: Update User (Re-enrollment)")
    print("-"*60)
    
    new_embedding = embedding1 + np.random.randn(384) * 0.05
    new_embedding = new_embedding / np.linalg.norm(new_embedding)
    
    update_result = db.update_user("user_001", new_embedding)
    print(f"Update result: {update_result['message']}")
    
    # ========================
    # Test 9: Top-K matching
    # ========================
    print("\nTest 9: Top-K Matching")
    print("-"*60)
    
    query = embedding2 + np.random.randn(384) * 0.03
    query = query / np.linalg.norm(query)
    
    topk_result = db.match_against_database(query, threshold=0.5, return_top_k=3)
    
    print(f"Top 3 matches:")
    for i, match in enumerate(topk_result['matches'], 1):
        print(f"  {i}. {match['user_name']} - {match['similarity']:.4f}")
    
    # ========================
    # Test 10: Database info
    # ========================
    print("\nTest 10: Database Information")
    print("-"*60)
    
    db.get_database_info()
    
    # ========================
    # Test 11: Delete user
    # ========================
    print("\nTest 11: Delete User")
    print("-"*60)
    
    delete_result = db.delete_user("user_003")
    print(f"Deletion result: {delete_result['message']}")
    
    print(f"Remaining users: {len(db.list_users())}")
    
    print("\n✓ All database tests completed!")
    print("="*60 + "\n")
