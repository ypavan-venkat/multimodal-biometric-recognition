"""
Webcam Authentication Module
Real-time facial biometric authentication using webcam.
- Capture frames from webcam using streamlit-webrtc
- Extract face embeddings in real-time
- Match against database
- Display live authentication results
"""

import cv2
import numpy as np
import torch
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
from PIL import Image
import threading
import time

# Import our biometric modules
from model import create_model
from preprocessing import BiometricPreprocessor
from database import BiometricDatabase


# ========================
# CONFIGURATION
# ========================

# RTC Configuration for WebRTC
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun1.l.google.com:19302"]}]}
)

# Camera settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FPS = 15


# ========================
# FACE DETECTION
# ========================

def load_face_detector():
    """
    Load pre-trained face detector using OpenCV (Haar Cascade).
    This is lightweight and works without deep learning frameworks.
    
    Returns:
        cv2.CascadeClassifier: Face detector
    """
    # Load pre-trained Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    return face_cascade


def detect_faces(frame, face_detector):
    """
    Detect faces in a frame.
    
    Args:
        frame (np.ndarray): Image frame
        face_detector: OpenCV cascade classifier
    
    Returns:
        list: List of face rectangles (x, y, w, h)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        maxSize=(300, 300)
    )
    return faces


def crop_face(frame, face_rect, padding=20):
    """
    Crop face region from frame with padding.
    
    Args:
        frame (np.ndarray): Input frame
        face_rect (tuple): Face rectangle (x, y, w, h)
        padding (int): Padding around face
    
    Returns:
        np.ndarray: Cropped face image
    """
    x, y, w, h = face_rect
    
    # Add padding
    x_start = max(0, x - padding)
    y_start = max(0, y - padding)
    x_end = min(frame.shape[1], x + w + padding)
    y_end = min(frame.shape[0], y + h + padding)
    
    cropped = frame[y_start:y_end, x_start:x_end]
    return cropped


# ========================
# FRAME PROCESSING
# ========================

class WebcamAuthenticator:
    """
    Handles real-time webcam authentication.
    """
    
    def __init__(self, database_path="database"):
        """
        Initialize webcam authenticator.
        
        Args:
            database_path (str): Path to biometric database
        """
        # Load models (cached)
        self.model_face = create_model(embedding_dim=128, input_channels=3, device='cpu')
        
        # Load preprocessor
        self.preprocessor = BiometricPreprocessor()
        
        # Load face detector
        self.face_detector = load_face_detector()
        
        # Load database
        self.db = BiometricDatabase(database_path=database_path)
        
        # State variables
        self.last_embedding = None
        self.last_match_result = None
        self.frame_count = 0
        self.embedding_enabled = False
    
    def process_frame(self, frame):
        """
        Process a single frame for authentication.
        
        Args:
            frame (np.ndarray): Input frame from webcam (BGR)
        
        Returns:
            dict: Processed frame info {
                'frame': processed frame with boxes,
                'faces_detected': int,
                'embedding': embedding or None,
                'match_result': match result or None
            }
        """
        result = {
            'frame': frame.copy(),
            'faces_detected': 0,
            'embedding': None,
            'match_result': None,
            'face_crop': None
        }
        
        # Detect faces
        faces = detect_faces(frame, self.face_detector)
        result['faces_detected'] = len(faces)
        
        if len(faces) == 0:
            return result
        
        # Process largest face (assuming main user is largest)
        largest_face = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = largest_face
        
        # Draw rectangle around face
        cv2.rectangle(result['frame'], (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(result['frame'], "Face Detected", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Process if embedding is enabled
        if self.embedding_enabled:
            try:
                # Crop face
                face_crop = crop_face(result['frame'], largest_face, padding=20)
                
                # Convert BGR to RGB
                face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                
                # Preprocess
                preprocessed = self.preprocessor.preprocess(
                    face_rgb,
                    modality='face',
                    enhance=True,
                    normalize=True,
                    target_size=(224, 224)
                )
                
                # Convert to tensor
                tensor = torch.from_numpy(preprocessed).float().unsqueeze(0)
                
                # Extract embedding
                embedding = self.model_face.extract_features(tensor)
                result['embedding'] = embedding
                self.last_embedding = embedding
                
                # Match against database
                if embedding is not None:
                    match_result = self.db.match_against_database(
                        embedding,
                        threshold=0.7,
                        return_top_k=1
                    )
                    result['match_result'] = match_result
                    self.last_match_result = match_result
                    
                    # Draw match result on frame
                    if match_result['found']:
                        best = match_result['best_match']
                        text = f"✓ {best['user_name']}: {best['similarity']:.3f}"
                        color = (0, 255, 0)  # Green
                    else:
                        text = "Unknown User"
                        color = (0, 0, 255)  # Red
                    
                    cv2.putText(result['frame'], text, (x, y + h + 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                result['face_crop'] = face_crop
            
            except Exception as e:
                print(f"Error processing frame: {e}")
        
        return result
    
    def enable_embedding(self):
        """Enable real-time embedding extraction."""
        self.embedding_enabled = True
    
    def disable_embedding(self):
        """Disable real-time embedding extraction."""
        self.embedding_enabled = False


# ========================
# STREAMLIT UI COMPONENTS
# ========================

def create_webcam_auth_page():
    """
    Create complete webcam authentication page for Streamlit app.
    """
    st.markdown("# 📹 Webcam Authentication")
    st.markdown("### Real-Time Facial Recognition")
    
    # Sidebar settings
    with st.sidebar:
        st.markdown("### ⚙️ Webcam Settings")
        
        mode = st.radio(
            "Webcam Mode",
            ["Monitor", "Authenticate", "Enroll"],
            help="Monitor: Just show webcam feed\nAuthenticate: Match against database\nEnroll: Add new user"
        )
        
        capture_interval = st.slider(
            "Update Interval (ms)",
            min_value=100,
            max_value=1000,
            value=200,
            step=100,
            help="How often to process frames"
        )
        
        threshold = st.slider(
            "Authentication Threshold",
            min_value=0.5,
            max_value=1.0,
            value=0.7,
            step=0.05
        )
        
        st.markdown("---")
        st.info("""
        **Tips:**
        - Ensure good lighting
        - Face should be clearly visible
        - Keep about 1 meter away
        - Look directly at camera
        """)
    
    # ========================
    # INITIALIZE AUTHENTICATOR
    # ========================
    
    if 'webcam_auth' not in st.session_state:
        st.session_state.webcam_auth = WebcamAuthenticator()
    
    auth = st.session_state.webcam_auth
    auth.db.match_against_database.__defaults__ = (0.7,)  # Update threshold
    
    # ========================
    # MONITOR MODE - Just show webcam
    # ========================
    
    if mode == "Monitor":
        st.markdown("### Live Camera Feed")
        st.markdown("Real-time video stream (no processing)")
        
        webrtc_ctx = webrtc_streamer(
            key="webcam-monitor",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": {"width": CAMERA_WIDTH}},
            async_processing=True,
        )
        
        if webrtc_ctx.state.playing:
            col1, col2 = st.columns(2)
            with col1:
                st.success("✓ Camera Active")
            with col2:
                st.info("Monitor Mode: No processing")
    
    # ========================
    # AUTHENTICATE MODE - Face matching
    # ========================
    
    elif mode == "Authenticate":
        st.markdown("### Live Authentication")
        st.markdown("Real-time facial recognition against database")
        
        # Create columns
        col1, col2 = st.columns([2, 1])
        
        with col1:
            webrtc_ctx = webrtc_streamer(
                key="webcam-auth",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTC_CONFIGURATION,
                media_stream_constraints={"video": {"width": CAMERA_WIDTH}},
                async_processing=True,
            )
            
            # Enable embedding
            if webrtc_ctx.state.playing:
                auth.enable_embedding()
                
                # Process frames
                if webrtc_ctx.video_processor:
                    frame = webrtc_ctx.video_processor.frame
                    if frame is not None:
                        result = auth.process_frame(frame)
                        
                        # Display processed frame
                        st.image(cv2.cvtColor(result['frame'], cv2.COLOR_BGR2RGB),
                                use_column_width=True)
        
        with col2:
            st.markdown("### 📊 Results")
            
            if auth.last_match_result is not None:
                match = auth.last_match_result
                
                if match['found']:
                    best = match['best_match']
                    st.success(f"✅ AUTHENTICATED")
                    st.metric("User", best['user_name'])
                    st.metric("Similarity", f"{best['similarity']:.4f}")
                    st.metric("Threshold", threshold)
                else:
                    st.warning("⚠️ NO MATCH")
                    if match['best_match']:
                        best = match['best_match']
                        st.metric("Closest Match", best['user_name'])
                        st.metric("Similarity", f"{best['similarity']:.4f}")
            else:
                st.info("📹 Waiting for frames...")
    
    # ========================
    # ENROLL MODE - Register new user
    # ========================
    
    elif mode == "Enroll":
        st.markdown("### Enroll New User")
        st.markdown("Register new user by capturing face from webcam")
        
        # User information
        user_id = st.text_input("User ID (e.g., user_001)")
        user_name = st.text_input("User Name (e.g., Alice)")
        
        # Webcam
        webrtc_ctx = webrtc_streamer(
            key="webcam-enroll",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": {"width": CAMERA_WIDTH}},
            async_processing=True,
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            capture_button = st.button("📸 Capture Face", use_container_width=True)
        
        with col2:
            enroll_button = st.button("✅ Enroll User", use_container_width=True)
        
        # Capture face
        if capture_button and webrtc_ctx.state.playing:
            auth.enable_embedding()
            
            if webrtc_ctx.video_processor:
                frame = webrtc_ctx.video_processor.frame
                if frame is not None:
                    result = auth.process_frame(frame)
                    
                    if result['faces_detected'] > 0:
                        st.image(cv2.cvtColor(result['face_crop'], cv2.COLOR_BGR2RGB),
                                caption="Captured Face", use_column_width=True)
                        
                        if result['embedding'] is not None:
                            st.success("✓ Face captured and embedded")
                            st.session_state.captured_embedding = result['embedding']
                    else:
                        st.error("❌ No face detected. Try again.")
        
        # Enroll user
        if enroll_button:
            if not user_id or not user_name:
                st.error("Please enter User ID and Name")
            elif 'captured_embedding' not in st.session_state:
                st.error("Please capture a face first")
            else:
                # Register user
                embedding = st.session_state.captured_embedding
                result = auth.db.register_user(user_id, embedding, user_name=user_name)
                
                if result['success']:
                    st.success(f"✓ User '{user_name}' enrolled successfully!")
                    st.balloons()
                    del st.session_state.captured_embedding
                else:
                    st.error(f"Error: {result['message']}")


# ========================
# EXAMPLE USAGE (Standalone)
# ========================

if __name__ == "__main__":
    # This allows the module to be run directly
    print("Webcam Authentication Module")
    print("="*60)
    print("\nTo use this in Streamlit app:")
    print("1. Add to imports: from webcam_auth import create_webcam_auth_page")
    print("2. Create new page: create_webcam_auth_page()")
    print("\nDependencies:")
    print("- streamlit-webrtc")
    print("- opencv-python")
    print("\nInstall with:")
    print("pip install streamlit-webrtc av")
