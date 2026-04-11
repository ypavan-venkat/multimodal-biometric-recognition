"""
Streamlit Application
Complete UI for Deep Learning-Based Multimodal Biometric Recognition System.
- Upload images for face, iris, and finger vein
- Extract embeddings using CNN models
- Perform feature-level fusion
- Authenticate using cosine similarity
- Display results with confidence scores
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import io
import matplotlib.pyplot as plt

# Import our custom modules
from data_loader import BiometricDataLoader
from preprocessing import BiometricPreprocessor
from model import create_model
from fusion import BiometricFusion
from matcher import BiometricMatcher
from database import BiometricDatabase

# Try to import webcam module (optional)
try:
    from webcam_auth import create_webcam_auth_page
    WEBCAM_AVAILABLE = True
except ImportError:
    WEBCAM_AVAILABLE = False


# ========================
# PAGE CONFIGURATION
# ========================

st.set_page_config(
    page_title="Multimodal Biometric Authentication System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ========================
# INITIALIZE SESSION STATE
# ========================

@st.cache_resource
def load_models():
    """
    Load all CNN models (cached to avoid reloading).
    This runs only once and reuses the models.
    """
    device = 'cpu'  # Always use CPU for compatibility
    
    # Load face model (RGB, 3 channels)
    model_face = create_model(embedding_dim=128, input_channels=3, device=device)
    
    # Load iris model (Grayscale, 1 channel)
    model_iris = create_model(embedding_dim=128, input_channels=1, device=device)
    
    # Load finger vein model (Grayscale, 1 channel)
    model_vein = create_model(embedding_dim=128, input_channels=1, device=device)
    
    return {
        'face': model_face,
        'iris': model_iris,
        'finger_vein': model_vein
    }


@st.cache_resource
def load_fusion_and_matcher():
    """
    Load fusion and matcher modules (cached).
    """
    fusion = BiometricFusion(
        embedding_dims={'face': 128, 'iris': 128, 'finger_vein': 128}
    )
    
    matcher = BiometricMatcher(threshold=0.7)
    
    return fusion, matcher


# ========================
# UTILITY FUNCTIONS
# ========================
      
def preprocess_image(image, modality):
    """
    Preprocess image for a specific modality.
    Returns tensor in shape (1, C, H, W)
    """

    img_array = np.array(image)

    preprocessor = BiometricPreprocessor()
    img = preprocessor.preprocess(
        img_array,
        modality=modality,
        enhance=True,
        normalize=True,
        target_size=(224, 224)
    )

    # Critical fix for shape handling

    if len(img.shape) == 2:
        # Grayscale to (1, H, W)
        img = np.expand_dims(img, axis=0)

    elif len(img.shape) == 3:
        # RGB to (C, H, W)
        img = np.transpose(img, (2, 0, 1))

    # Convert safely to tensor
    tensor = torch.from_numpy(img.copy()).float()

    # Add batch dimension to (1, C, H, W)
    tensor = tensor.unsqueeze(0)

    return tensor

def extract_embedding(image_tensor, model):
    """
    Extract embedding from preprocessed image.
    
    Args:
        image_tensor (torch.Tensor): Preprocessed image (1, C, H, W)
        model: CNN model
    
    Returns:
        torch.Tensor: Embedding vector (1, 128)
    """
    with torch.no_grad():
        embedding = model.extract_features(image_tensor)
    
    return embedding


def display_image_preview(image, title, col):
    """Display image preview in a column."""
    with col:
        st.image(image, caption=title, use_column_width=True)


# ========================
# MAIN APP LAYOUT
# ========================

def main():
    """Main application function."""
    
    # Header
    st.title("Multimodal Biometric Authentication System")
    st.markdown("Deep learning-based authentication combining face, iris, and finger vein recognition")
    
    st.divider()
    
    # Sidebar for settings
    with st.sidebar:
        st.header("Configuration")
        
        threshold = st.slider(
            "Authentication Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.7,
            step=0.05,
            help="Similarity score required for successful authentication"
        )
        
        enable_enhancement = st.checkbox(
            "Enable Image Enhancement",
            value=True,
            help="Apply preprocessing filters to improve image quality"
        )
        
        st.divider()
        
        st.header("System Information")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Device", "CPU")
        with col2:
            st.metric("Status", "Ready")
        
        st.markdown("""
        **Specifications**
        - Embedding Dimension: 128 per modality
        - Fused Dimension: 384 (128 × 3)
        - Distance Metric: Cosine Similarity
        - Modalities: 3 (Face, Iris, Vein)
        """)
    
    # Load models
    models = load_models()
    fusion, matcher = load_fusion_and_matcher()
    matcher.set_threshold(threshold)
    preprocessor = BiometricPreprocessor()
    database = BiometricDatabase()
    
    # Tab selection for different modes
    tab_names = ["Authentication", "Webcam"] if WEBCAM_AVAILABLE else ["Authentication"]
    tabs = st.tabs(tab_names)
    
    # ========================
    # TAB 1: AUTHENTICATION
    # ========================
    
    with tabs[0]:
        
        # Section: Upload Query Sample
        st.header("Upload Query Sample")
        st.markdown("Provide biometric images to authenticate against a reference sample.")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Face Image")
            face_file = st.file_uploader(
                "Select face image",
                type=['jpg', 'jpeg', 'png'],
                key='face_upload'
            )
        
        with col2:
            st.subheader("Iris Image")
            iris_file = st.file_uploader(
                "Select iris image",
                type=['jpg', 'jpeg', 'png'],
                key='iris_upload'
            )
        
        with col3:
            st.subheader("Finger Vein Image")
            vein_file = st.file_uploader(
                "Select finger vein image",
                type=['jpg', 'jpeg', 'png'],
                key='vein_upload'
            )
        
        # Check if all images uploaded
        if not (face_file and iris_file and vein_file):
            st.info("Upload all three biometric images to continue.")
            st.stop()
        
        st.divider()
        
        # Section: Query Preview
        st.header("Query Sample Preview")
        
        try:
            face_image = Image.open(face_file).convert('RGB')
            iris_image = Image.open(iris_file).convert('RGB')
            vein_image = Image.open(vein_file).convert('RGB')
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(face_image, caption="Face", use_column_width=True)
            with col2:
                st.image(iris_image, caption="Iris", use_column_width=True)
            with col3:
                st.image(vein_image, caption="Finger Vein", use_column_width=True)
            
        except Exception as e:
            st.error(f"Error loading images: {e}")
            st.stop()
        
        st.divider()
        
        # Section: Upload Reference Sample
        st.header("Upload Reference Sample")
        st.markdown("Upload reference biometric images from an enrolled user.")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Reference Face")
            ref_face_file = st.file_uploader(
                "Select reference face",
                type=['jpg', 'jpeg', 'png'],
                key='ref_face_upload'
            )
        
        with col2:
            st.subheader("Reference Iris")
            ref_iris_file = st.file_uploader(
                "Select reference iris",
                type=['jpg', 'jpeg', 'png'],
                key='ref_iris_upload'
            )
        
        with col3:
            st.subheader("Reference Vein")
            ref_vein_file = st.file_uploader(
                "Select reference vein",
                type=['jpg', 'jpeg', 'png'],
                key='ref_vein_upload'
            )
        
        # Check if all reference images uploaded
        if not (ref_face_file and ref_iris_file and ref_vein_file):
            st.info("Upload reference samples from an enrolled user to proceed.")
            st.stop()
        
        st.divider()
        
        # Section: Processing
        st.header("Processing Biometric Data")
        
        with st.spinner("Processing biometric images..."):
            try:
                # Load and preprocess query images
                face_tensor = preprocess_image(face_image, 'face')
                iris_tensor = preprocess_image(iris_image, 'iris')
                vein_tensor = preprocess_image(vein_image, 'finger_vein')
                
                # Extract embeddings
                face_embedding = extract_embedding(face_tensor, models['face'])
                iris_embedding = extract_embedding(iris_tensor, models['iris'])
                vein_embedding = extract_embedding(vein_tensor, models['finger_vein'])
                
                # Fuse embeddings
                embeddings_dict = {
                    'face': face_embedding,
                    'iris': iris_embedding,
                    'finger_vein': vein_embedding
                }
                fused_embedding = fusion.fuse(embeddings_dict, normalize=True)
                
                # Load and preprocess reference images
                ref_face_image = Image.open(ref_face_file).convert('RGB')
                ref_iris_image = Image.open(ref_iris_file).convert('RGB')
                ref_vein_image = Image.open(ref_vein_file).convert('RGB')
                
                ref_face_tensor = preprocess_image(ref_face_image, 'face')
                ref_iris_tensor = preprocess_image(ref_iris_image, 'iris')
                ref_vein_tensor = preprocess_image(ref_vein_image, 'finger_vein')
                
                # Extract reference embeddings
                ref_face_emb = extract_embedding(ref_face_tensor, models['face'])
                ref_iris_emb = extract_embedding(ref_iris_tensor, models['iris'])
                ref_vein_emb = extract_embedding(ref_vein_tensor, models['finger_vein'])
                
                # Fuse reference embeddings
                ref_embeddings_dict = {
                    'face': ref_face_emb,
                    'iris': ref_iris_emb,
                    'finger_vein': ref_vein_emb
                }
                ref_fused_embedding = fusion.fuse(ref_embeddings_dict, normalize=True)
                
                # Calculate similarity
                similarity_score = torch.nn.functional.cosine_similarity(
                    fused_embedding, ref_fused_embedding, dim=1
                ).item()
                
                is_authenticated = similarity_score >= threshold
                
            except Exception as e:
                st.error(f"Error during processing: {e}")
                st.stop()
        
        st.success("Processing completed successfully")
        
        st.divider()
        
        # Section: Authentication Result
        st.header("Authentication Result")
        
        # Display result
        if is_authenticated:
            st.success("AUTHENTICATED - Biometric signatures match successfully")
        else:
            st.error("NOT AUTHENTICATED - Biometric signatures do not match")
        
        # Main metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Similarity Score", f"{similarity_score:.4f}")
        with col2:
            st.metric("Threshold", f"{threshold:.4f}")
        with col3:
            margin = similarity_score - threshold
            st.metric("Margin", f"{margin:+.4f}")
        with col4:
            confidence_pct = (similarity_score * 100)
            st.metric("Confidence", f"{confidence_pct:.1f}%")
        
        st.divider()
        
        # Detailed Analysis Section
        st.header("Detailed Analysis")
        
        detail_tabs = st.tabs(["Summary", "Modality Breakdown", "Technical Information"])
        
        with detail_tabs[0]:
            st.subheader("Authentication Summary")
            
            summary_col1, summary_col2, summary_col3 = st.columns(3)
            
            with summary_col1:
                st.metric("Similarity Score", f"{similarity_score:.4f}")
            
            with summary_col2:
                st.metric("Threshold", f"{threshold:.4f}")
            
            with summary_col3:
                st.metric("Decision", "MATCH" if is_authenticated else "NO MATCH")
            
            st.subheader("Confidence Visualization")
            st.progress(similarity_score)
            st.caption(f"Overall similarity: {similarity_score:.2%}")
        
        with detail_tabs[1]:
            st.subheader("Per-Modality Similarity")
            
            # Calculate per-modality similarities
            face_sim = torch.nn.functional.cosine_similarity(face_embedding, ref_face_emb, dim=1).item()
            iris_sim = torch.nn.functional.cosine_similarity(iris_embedding, ref_iris_emb, dim=1).item()
            vein_sim = torch.nn.functional.cosine_similarity(vein_embedding, ref_vein_emb, dim=1).item()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Face Similarity", f"{face_sim:.4f}")
            with col2:
                st.metric("Iris Similarity", f"{iris_sim:.4f}")
            with col3:
                st.metric("Finger Vein Similarity", f"{vein_sim:.4f}")
            
            st.subheader("Modality Comparison")
            fig, ax = plt.subplots(figsize=(10, 5))
            modalities = ['Face', 'Iris', 'Finger Vein']
            similarities = [face_sim, iris_sim, vein_sim]
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
            
            bars = ax.bar(modalities, similarities, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
            ax.axhline(y=threshold, color='red', linestyle='--', linewidth=2, label=f'Threshold ({threshold:.2f})')
            ax.set_ylim([0, 1])
            ax.set_ylabel('Similarity Score')
            ax.set_xlabel('Modality')
            ax.set_title('Similarity Scores by Modality')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        with detail_tabs[2]:
            st.subheader("Embedding Dimensions")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Query Embeddings**")
                st.code(f"""Face: {face_embedding.shape}
Iris: {iris_embedding.shape}
Finger Vein: {vein_embedding.shape}
Fused: {fused_embedding.shape}""", language="text")
            
            with col2:
                st.markdown("**Reference Embeddings**")
                st.code(f"""Face: {ref_face_emb.shape}
Iris: {ref_iris_emb.shape}
Finger Vein: {ref_vein_emb.shape}
Fused: {ref_fused_embedding.shape}""", language="text")
            
            st.subheader("System Configuration")
            st.code(f"""Device: CPU
Embedding Dimension: 128 per modality
Total Fused Dimension: 384 (3 × 128)
Distance Metric: Cosine Similarity
Authentication Threshold: {threshold}
Image Enhancement: {'Enabled' if enable_enhancement else 'Disabled'}""", language="text")
    
    # ========================
    # TAB 2: WEBCAM MODE
    # ========================
    
    if WEBCAM_AVAILABLE and len(tabs) > 1:
        with tabs[1]:
            create_webcam_auth_page()
    elif len(tabs) > 1:
        with tabs[1]:
            st.warning("""
            Webcam mode is not available. To enable it, install the required packages:
            
            ```bash
            pip install streamlit-webrtc av
            ```
            
            Then restart the application.
            """)


# ========================
# RUN APP
# ========================

if __name__ == "__main__":
    main()
