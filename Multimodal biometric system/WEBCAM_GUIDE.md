# 📹 Webcam Authentication Guide

## Overview

The biometric system now includes **real-time webcam authentication** using the `streamlit-webrtc` library. This allows:

- ✅ **Live Face Capture**: Continuous video stream from webcam
- ✅ **Real-Time Embedding Extraction**: Process frames and extract embeddings on-the-fly
- ✅ **1-to-N Matching**: Match live face against all enrolled users in database
- ✅ **Instant Results**: See authentication results in real-time
- ✅ **User Enrollment**: Enroll new users directly from webcam

---

## Installation

### Basic Installation (File Upload Mode)
```bash
pip install -r requirements.txt
```

### With Webcam Support
```bash
pip install -r requirements.txt
pip install -r requirements-webcam.txt
```

Or install manually:
```bash
pip install streamlit-webrtc==0.47.0 av==10.0.0
```

---

## Usage

### Starting the Application

```bash
streamlit run app.py
```

The app will open in your browser. You should see **two tabs**:
1. 📤 **File Upload** - Upload images for authentication
2. 📹 **Webcam Auth** - Real-time face authentication

---

## Webcam Mode Features

### 1. Monitor Mode 📹

**View live webcam feed without any processing.**

- Camera active indicator
- Real-time video stream
- No computations, just viewing

**Use Case**: Check camera setup, lighting, positioning

### 2. Authenticate Mode 🔐

**Real-time facial recognition against enrolled users.**

**How it works:**
1. Select "Authenticate" from the Webcam Mode dropdown
2. Camera displays live feed with face detection
3. Green rectangle shows detected face
4. System extracts embedding every frame
5. Compares against all enrollment in database
6. Shows best match + similarity score
7. Real-time result panel shows:
   - Matched user name
   - Similarity score
   - Authentication threshold
   - Color-coded result (green = match, red = no match)

**What to do:**
- Look directly at camera
- Keep face fully visible in frame
- Ensure good lighting
- Stay about 1-2 meter away
- Results update every 0.2-1 second (configurable)

**Display:**
```
📊 Results

✅ AUTHENTICATED
User: Alice
Similarity: 0.8523
Threshold: 0.7000
```

### 3. Enroll Mode 👤

**Register new users directly from webcam.**

**Steps:**
1. Select "Enroll" from the Webcam Mode dropdown
2. Enter User ID (e.g., "user_001")
3. Enter User Name (e.g., "Alice")
4. Position face in camera
5. Click 📸 "Capture Face" button
6. System detects and extracts embedding
7. See cropped face preview
8. Click ✅ "Enroll User" button
9. User is saved to database

**Result:**
```
✓ User 'Alice' enrolled successfully!

Saved to: database/user_001/
```

---

## System Architecture

### Webcam Processing Pipeline

```
📹 Webcam Frame
    ↓
🔍 Face Detection (Haar Cascade)
    ↓
✂️  Crop Face Region
    ↓
🎨 Preprocess (Resize, Normalize, Enhance)
    ↓
🧠 CNN Feature Extraction (128-D)
    ↓
🔄 Feature Normalization (L2)
    ↓
⚡ Cosine Similarity (1-to-N)
    ↓
📊 Match Against Database
    ↓
✅ Authentication Result
```

### Components Used

- **Face Detection**: OpenCV Haar Cascade (CPU-efficient, no GPU needed)
- **Embedding Extraction**: PyTorch CNN model (same as file upload mode)
- **Matching**: Scikit-learn cosine similarity
- **Streaming**: streamlit-webrtc (WebRTC for browser-based capture)

---

## Configuration

### In Sidebar (Webcam Tab)

**Webcam Mode** (Radio button)
- **Monitor**: Just stream video
- **Authenticate**: Real-time matching
- **Enroll**: Register new user

**Update Interval** (Slider)
- Range: 100-1000 ms
- Default: 200 ms
- Lower = more frequent processing (slower but more responsive)
- Higher = less frequent (faster but less responsive)

**Authentication Threshold** (Slider)
- Range: 0.5-1.0
- Default: 0.7
- Higher = stricter authentication (fewer false positives)
- Lower = more lenient (more false positives)

---

## Performance & Limitations

### Performance Metrics

| Metric | Value |
|--------|-------|
| **Face Detection Time** | ~50-100 ms |
| **Embedding Extraction** | ~200-300 ms |
| **1-to-N Matching (100 users)** | ~100 ms |
| **Total Latency** | ~400-500 ms per frame |
| **FPS** | 2-5 FPS (depending on update interval) |
| **CPU Usage** | 15-30% (on modern CPU) |
| **Memory** | ~800 MB - 1 GB |

### Browser Compatibility

✅ **Supported:**
- Chrome / Chromium (best support)
- Edge
- Firefox (may have issues)
- Safari (limited support)

❌ **Not Supported:**
- Safari on iOS
- Internet Explorer

### Known Limitations

1. **Update Interval**: Processing happens every N milliseconds, not every frame
2. **Accuracy**: Face-only matching (no iris/vein). Use full multimodal for production
3. **Indoor Only**: Works best in controlled lighting
4. **One Face**: Only processes largest face in frame (assumes one person)
5. **Latency**: ~400-500ms per update (not real-time)

---

## Troubleshooting

### Problem: "Permission Denied" for Camera

**Solution:**
1. Check browser permissions:
   - Chrome: Settings → Privacy → Manage permissions → Camera
   - Allow camera access for `localhost:8501`
2. Reload page (Ctrl+R or Cmd+R)
3. Restart browser if needed

### Problem: No Camera Stream Appears

**Solution:**
1. Check if camera is connected: `ls /dev/video0` (Linux) or Device Manager (Windows)
2. Ensure no other app is using camera
3. Try different browser
4. Check firewall settings

### Problem: Face Not Detected

**Solution:**
1. Improve lighting (move to brighter area)
2. Ensure face is clearly visible
3. Distance: 0.5-1.5 meter away
4. Look directly at camera
5. No extreme angles or rotations

### Problem: Low Similarity Scores

**Solution:**
1. Ensure you're the same person as enrolled
2. Check if face is fully visible
3. Improve lighting conditions
4. Lower the threshold (in sidebar)
5. Re-enroll with better face images

### Problem: Webcam Tab Missing

**Solution:**
1. Install webcam dependencies:
   ```bash
   pip install -r requirements-webcam.txt
   ```
2. Restart the Streamlit app:
   ```bash
   streamlit run app.py
   ```

### Problem: Slow Performance

**Solution:**
1. Increase Update Interval (less frequent processing)
2. Close other applications
3. Check CPU/memory with `top` (Linux) or Task Manager (Windows)
4. Use simpler face detection settings

---

## Integration with Database

### Automatic Database Usage

The webcam module automatically integrates with the database:

```python
db = BiometricDatabase(database_path="database")

# Enroll mode saves to database
db.register_user(user_id, embedding, user_name)

# Authenticate mode queries database
match_result = db.match_against_database(embedding, threshold=0.7)
```

### Database Structure

```
database/
├── metadata.json           # User registry
├── user_001/
│   └── embedding.npy       # Face embedding
├── user_002/
│   └── embedding.npy
└── ...
```

---

## Advanced Usage

### Process Custom Video File

```python
import cv2
from webcam_auth import WebcamAuthenticator

auth = WebcamAuthenticator()

# Open video file
cap = cv2.VideoCapture('video.mp4')

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Process frame
    result = auth.process_frame(frame)
    
    # Display result
    cv2.imshow('Authentication', result['frame'])
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

### Process Image from File

```python
from webcam_auth import WebcamAuthenticator
import cv2

auth = WebcamAuthenticator()

# Load image
image = cv2.imread('face.jpg')

# Process
result = auth.process_frame(image)

# Get embedding
embedding = result['embedding']
match = result['match_result']

print(f"Best match: {match['best_match']}")
```

### Batch Enrollment

```python
from webcam_auth import WebcamAuthenticator
import os

auth = WebcamAuthenticator()

# Enroll all users from folder
for user_id in os.listdir('enrollments/'):
    user_path = f'enrollments/{user_id}'
    
    # Process all images
    embeddings = []
    for image_file in os.listdir(user_path):
        frame = cv2.imread(f'{user_path}/{image_file}')
        result = auth.process_frame(frame)
        if result['embedding'] is not None:
            embeddings.append(result['embedding'])
    
    # Average embedding for better accuracy
    avg_embedding = np.mean(embeddings, axis=0)
    
    # Enroll
    auth.db.register_user(user_id, avg_embedding, user_name=user_id)
```

---

## Security Considerations

⚠️ **Important for Production:**

1. **Liveness Detection**: Add check to prevent photo/video spoofing
2. **Face Anti-Spoofing**: Use face liveness detection library
3. **Encryption**: Secure database with encryption
4. **HTTPS**: Use HTTPS in production (not HTTP)
5. **Access Control**: Implement user authentication before biometric auth
6. **Audit Logging**: Log all authentication attempts
7. **Backup**: Regular database backups

---

## Comparison: File Upload vs Webcam

| Feature | File Upload | Webcam |
|---------|------------|--------|
| **Easy to use** | ✅ Yes | ✅ Yes |
| **Real-time** | ❌ No | ✅ Yes (≈500ms) |
| **Multimodal** | ✅ Yes (face+iris+vein) | ✅ Face only |
| **Accuracy** | ✅ High | ✅ Good |
| **Setup** | Simple | Moderate (needs browser access) |
| **Latency** | 1-2 seconds | 400-500 ms |
| **Best for** | Enrollment, verification | Quick authentication |

---

## Next Steps

1. **Install Webcam Dependencies**:
   ```bash
   pip install streamlit-webrtc av
   ```

2. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

3. **Test Webcam Mode**:
   - Click "📹 Webcam Auth" tab
   - Select "Monitor" to test camera
   - Select "Authenticate" to test matching
   - Select "Enroll" to add new users

4. **Customize** (Optional):
   - Adjust thresholds in settings
   - Modify update interval
   - Fine-tune face detection parameters

---

## Support & Issues

For issues or feature requests:

1. Check troubleshooting section above
2. Review [streamlit-webrtc issues](https://github.com/streamlit/streamlit-webrtc/issues)
3. Check your browser console for errors (F12)
4. Try different browser
5. File issue with system details

---

## References

- [streamlit-webrtc Documentation](https://github.com/streamlit/streamlit-webrtc)
- [OpenCV Face Detection](https://docs.opencv.org/master/db/d28/tutorial_cascade_classifier.html)
- [WebRTC Standards](https://www.w3.org/TR/webrtc/)

---

**Happy authenticating! 🔐**
