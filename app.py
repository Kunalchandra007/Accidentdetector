"""
Accident Detection System - Web Application
Upload videos to detect accidents and send alerts to emergency services
"""

import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
import numpy as np
from pathlib import Path
import time
from datetime import datetime
import os

# Page configuration
st.set_page_config(
    page_title="Accident Detection System",
    page_icon="🚨",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .alert-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        font-weight: bold;
    }
    .alert-danger {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        color: #c62828;
    }
    .alert-success {
        background-color: #e8f5e9;
        border-left: 5px solid #4caf50;
        color: #2e7d32;
    }
    .alert-info {
        background-color: #e3f2fd;
        border-left: 5px solid #2196f3;
        color: #1565c0;
    }
    .stat-box {
        background-color: #f5f5f5;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'accident_detected' not in st.session_state:
    st.session_state.accident_detected = False
if 'alert_sent' not in st.session_state:
    st.session_state.alert_sent = False
if 'detection_count' not in st.session_state:
    st.session_state.detection_count = 0

@st.cache_resource
def load_model():
    """Load the trained YOLO model"""
    model_path = "runs/detect/train/weights/best.pt"
    if not Path(model_path).exists():
        st.error(f"Model not found at {model_path}. Please train the model first.")
        return None
    return YOLO(model_path)

def send_alert_to_police(location, timestamp, confidence):
    """Simulate sending alert to police station"""
    time.sleep(0.5)  # Simulate network delay
    return {
        "status": "SUCCESS",
        "recipient": "City Police Station",
        "contact": "+1-911-POLICE",
        "location": location,
        "timestamp": timestamp,
        "confidence": confidence,
        "response_time": "5-7 minutes"
    }

def send_alert_to_hospital(location, timestamp, severity):
    """Simulate sending alert to hospital"""
    time.sleep(0.5)  # Simulate network delay
    return {
        "status": "SUCCESS",
        "recipient": "City General Hospital",
        "contact": "+1-911-AMBULANCE",
        "location": location,
        "timestamp": timestamp,
        "severity": severity,
        "ambulance_dispatched": True,
        "eta": "8-10 minutes"
    }

def process_video(video_path, model, confidence_threshold=0.25):
    """Process video and detect accidents"""
    cap = cv2.VideoCapture(video_path)
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create temporary output file
    output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    accident_frames = []
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run detection
        results = model.predict(frame, conf=confidence_threshold, verbose=False)
        
        # Draw detections
        annotated_frame = results[0].plot()
        
        # Check for accidents
        if len(results[0].boxes) > 0:
            accident_frames.append(frame_count)
            st.session_state.accident_detected = True
            st.session_state.detection_count += len(results[0].boxes)
        
        out.write(annotated_frame)
        frame_count += 1
        
        # Update progress
        progress = frame_count / total_frames
        progress_bar.progress(progress)
        status_text.text(f"Processing frame {frame_count}/{total_frames}")
    
    cap.release()
    out.release()
    progress_bar.empty()
    status_text.empty()
    
    return output_path, accident_frames, total_frames

def main():
    # Header
    st.markdown('<p class="main-header">🚨 Accident Detection System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Real-Time Accident Detection & Emergency Alert System</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        confidence = st.slider("Detection Confidence", 0.1, 1.0, 0.25, 0.05)
        
        st.markdown("---")
        st.header("📍 Location Settings")
        location = st.text_input("Current Location", "Highway 101, Mile Marker 45")
        
        st.markdown("---")
        st.header("📞 Emergency Contacts")
        st.info("**Police Station**\n📞 +1-911-POLICE")
        st.info("**Hospital**\n📞 +1-911-AMBULANCE")
        
        st.markdown("---")
        st.header("ℹ️ About")
        st.write("This system uses YOLOv8 AI model to detect accidents in real-time and automatically alerts emergency services.")
    
    # Main content
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown('<div class="stat-box">', unsafe_allow_html=True)
        st.metric("Model Status", "✅ Active")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="stat-box">', unsafe_allow_html=True)
        st.metric("Detections", st.session_state.detection_count)
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="stat-box">', unsafe_allow_html=True)
        alert_status = "🔴 Alert Sent" if st.session_state.alert_sent else "🟢 Monitoring"
        st.metric("Status", alert_status)
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # File upload
    st.header("📹 Upload Video for Analysis")
    uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov', 'mkv'])
    
    if uploaded_file is not None:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_path = tmp_file.name
        
        # Display original video
        st.subheader("📥 Uploaded Video")
        st.video(uploaded_file)
        
        # Process button
        if st.button("🔍 Analyze Video for Accidents", type="primary"):
            st.session_state.accident_detected = False
            st.session_state.alert_sent = False
            st.session_state.detection_count = 0
            
            # Load model
            with st.spinner("Loading AI model..."):
                model = load_model()
            
            if model is None:
                return
            
            st.success("✅ Model loaded successfully!")
            
            # Process video
            st.info("🔄 Processing video... This may take a few moments.")
            output_path, accident_frames, total_frames = process_video(video_path, model, confidence)
            
            # Display results
            st.markdown("---")
            st.header("📊 Analysis Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📹 Processed Video")
                st.video(output_path)
            
            with col2:
                st.subheader("📈 Detection Statistics")
                st.metric("Total Frames", total_frames)
                st.metric("Frames with Accidents", len(accident_frames))
                st.metric("Total Accidents Detected", st.session_state.detection_count)
                
                if len(accident_frames) > 0:
                    detection_rate = (len(accident_frames) / total_frames) * 100
                    st.metric("Detection Rate", f"{detection_rate:.2f}%")
            
            # Alert section
            if st.session_state.accident_detected:
                st.markdown("---")
                st.markdown('<div class="alert-box alert-danger">⚠️ ACCIDENT DETECTED! Initiating emergency protocol...</div>', unsafe_allow_html=True)
                
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                # Send alerts
                with st.spinner("📡 Sending alerts to emergency services..."):
                    # Alert to police
                    police_response = send_alert_to_police(location, timestamp, confidence)
                    
                    # Alert to hospital
                    hospital_response = send_alert_to_hospital(location, timestamp, "High")
                    
                    st.session_state.alert_sent = True
                
                # Display alert confirmations
                st.success("✅ Emergency alerts sent successfully!")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 🚓 Police Station Alert")
                    st.markdown(f"""
                    <div class="alert-box alert-info">
                    <strong>Status:</strong> {police_response['status']}<br>
                    <strong>Recipient:</strong> {police_response['recipient']}<br>
                    <strong>Contact:</strong> {police_response['contact']}<br>
                    <strong>Location:</strong> {police_response['location']}<br>
                    <strong>Time:</strong> {police_response['timestamp']}<br>
                    <strong>Confidence:</strong> {police_response['confidence']*100:.1f}%<br>
                    <strong>ETA:</strong> {police_response['response_time']}
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("### 🏥 Hospital Alert")
                    st.markdown(f"""
                    <div class="alert-box alert-info">
                    <strong>Status:</strong> {hospital_response['status']}<br>
                    <strong>Recipient:</strong> {hospital_response['recipient']}<br>
                    <strong>Contact:</strong> {hospital_response['contact']}<br>
                    <strong>Location:</strong> {hospital_response['location']}<br>
                    <strong>Time:</strong> {hospital_response['timestamp']}<br>
                    <strong>Severity:</strong> {hospital_response['severity']}<br>
                    <strong>Ambulance:</strong> {'Dispatched ✅' if hospital_response['ambulance_dispatched'] else 'Pending'}<br>
                    <strong>ETA:</strong> {hospital_response['eta']}
                    </div>
                    """, unsafe_allow_html=True)
                
                # Timeline
                st.markdown("---")
                st.markdown("### 📋 Emergency Response Timeline")
                st.markdown(f"""
                - ✅ **{timestamp}** - Accident detected by AI system
                - ✅ **{timestamp}** - Alert sent to Police Station
                - ✅ **{timestamp}** - Alert sent to Hospital
                - 🚓 **ETA {police_response['response_time']}** - Police arrival expected
                - 🚑 **ETA {hospital_response['eta']}** - Ambulance arrival expected
                """)
                
            else:
                st.markdown('<div class="alert-box alert-success">✅ No accidents detected in the video. All clear!</div>', unsafe_allow_html=True)
            
            # Cleanup
            try:
                os.unlink(video_path)
                os.unlink(output_path)
            except:
                pass
    
    else:
        st.info("👆 Please upload a video file to begin accident detection analysis.")
        
        # Demo section
        st.markdown("---")
        st.header("🎬 How It Works")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 1️⃣ Upload Video")
            st.write("Upload a video from traffic cameras or dashcams")
        
        with col2:
            st.markdown("### 2️⃣ AI Analysis")
            st.write("YOLOv8 AI model analyzes each frame for accidents")
        
        with col3:
            st.markdown("### 3️⃣ Auto Alert")
            st.write("Automatic alerts sent to police and hospitals")

if __name__ == "__main__":
    main()
