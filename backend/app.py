"""
Flask Backend API for Accident Detection System
Supports video upload and webcam streaming
"""

from flask import Flask, request, jsonify, Response, send_file
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import tempfile
import os
from datetime import datetime
from pathlib import Path
import json
from webcam_detection import WebcamDetector, generate_frames

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

# Load models
ACCIDENT_MODEL_PATH = "runs/detect/train/weights/best.pt"
accident_model = None
car_model = None

def load_models():
    global accident_model, car_model
    
    # Load accident detection model
    if accident_model is None:
        if Path(ACCIDENT_MODEL_PATH).exists():
            accident_model = YOLO(ACCIDENT_MODEL_PATH)
            print("✅ Accident detection model loaded successfully!")
        else:
            print(f"⚠️ Accident model not found at {ACCIDENT_MODEL_PATH}")
    
    # Load pre-trained YOLOv8 for car detection
    if car_model is None:
        try:
            car_model = YOLO('yolov8n.pt')  # Nano model for fast detection
            print("✅ Car detection model loaded successfully!")
        except Exception as e:
            print(f"⚠️ Car detection model error: {e}")
    
    return accident_model, car_model

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'accident_model_loaded': accident_model is not None,
        'car_model_loaded': car_model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/model/info', methods=['GET'])
def model_info():
    """Get model information"""
    acc_model, car_model_obj = load_models()
    
    return jsonify({
        'accident_model': {
            'loaded': acc_model is not None,
            'classes': acc_model.names if acc_model else None,
        },
        'car_model': {
            'loaded': car_model_obj is not None,
            'classes': ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck'] if car_model_obj else None,
        },
        'input_size': 640,
        'status': 'ready'
    })

@app.route('/api/detect/video', methods=['POST'])
def detect_video():
    """Process uploaded video for accident detection"""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    video_file = request.files['video']
    confidence = float(request.form.get('confidence', 0.25))
    
    # Save uploaded video
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        video_file.save(tmp_file.name)
        video_path = tmp_file.name
    
    try:
        acc_model, _ = load_models()
        if acc_model is None:
            return jsonify({'error': 'Accident model not loaded'}), 500
        
        m = acc_model
        
        # Process video
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create output video
        output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        detections = []
        frame_count = 0
        accident_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Run detection
            results = m.predict(frame, conf=confidence, verbose=False)
            annotated_frame = results[0].plot()
            
            # Count detections
            num_detections = len(results[0].boxes)
            if num_detections > 0:
                accident_count += num_detections
                detections.append({
                    'frame': frame_count,
                    'count': num_detections,
                    'timestamp': frame_count / fps
                })
            
            out.write(annotated_frame)
            frame_count += 1
        
        cap.release()
        out.release()
        
        # Read output video and encode to base64
        with open(output_path, 'rb') as f:
            video_data = base64.b64encode(f.read()).decode('utf-8')
        
        # Cleanup
        os.unlink(video_path)
        os.unlink(output_path)
        
        # Send alerts if accidents detected
        alerts = []
        if accident_count > 0:
            alerts = send_emergency_alerts(accident_count, confidence)
        
        return jsonify({
            'success': True,
            'total_frames': total_frames,
            'accident_frames': len(detections),
            'total_accidents': accident_count,
            'detections': detections,
            'video_data': video_data,
            'alerts': alerts
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/detect/frame', methods=['POST'])
def detect_frame():
    """Detect both cars and accidents simultaneously in a single frame"""
    try:
        data = request.json
        image_data = data.get('image')
        confidence = float(data.get('confidence', 0.25))
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data.split(',')[1])
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        frame_copy = frame.copy()
        
        # Load both models
        acc_model, car_model_obj = load_models()
        
        # Step 1: Detect vehicles (cars, motorcycles, buses, trucks)
        vehicle_detections = []
        vehicle_count = 0
        
        if car_model_obj is not None:
            # Filter for vehicles: car(2), motorcycle(3), bus(5), truck(7)
            car_results = car_model_obj.predict(
                frame, 
                conf=confidence, 
                verbose=False, 
                classes=[2, 3, 5, 7]
            )
            
            # Draw vehicle detections in GREEN
            for box in car_results[0].boxes:
                class_id = int(box.cls[0])
                class_name = car_model_obj.names[class_id]
                conf = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                vehicle_detections.append({
                    'type': 'vehicle',
                    'confidence': conf,
                    'class': class_id,
                    'class_name': class_name,
                    'bbox': bbox.tolist()
                })
                vehicle_count += 1
                
                # Draw green box for vehicles
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f'{class_name} {conf:.2f}'
                cv2.putText(frame_copy, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Step 2: Detect accidents
        accident_detections = []
        accident_count = 0
        
        if acc_model is not None:
            acc_results = acc_model.predict(frame, conf=confidence, verbose=False)
            
            # Draw accident detections in RED
            for box in acc_results[0].boxes:
                class_id = int(box.cls[0])
                class_name = acc_model.names[class_id]
                conf = float(box.conf[0])
                bbox = box.xyxy[0].cpu().numpy()
                
                accident_detections.append({
                    'type': 'accident',
                    'confidence': conf,
                    'class': class_id,
                    'class_name': class_name,
                    'bbox': bbox.tolist()
                })
                accident_count += 1
                
                # Draw red box for accidents
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f'ACCIDENT! {conf:.2f}'
                cv2.putText(frame_copy, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Add info overlay
        info_text = f'Vehicles: {vehicle_count} | Accidents: {accident_count}'
        cv2.putText(frame_copy, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame_copy, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1)
        
        # Encode result
        _, buffer = cv2.imencode('.jpg', frame_copy)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Combine all detections
        all_detections = vehicle_detections + accident_detections
        
        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{img_base64}',
            'detections': all_detections,
            'vehicle_count': vehicle_count,
            'accident_count': accident_count,
            'accident_detected': accident_count > 0,
            'vehicle_detections': vehicle_detections,
            'accident_detections': accident_detections
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/alerts/send', methods=['POST'])
def send_alerts():
    """Send emergency alerts"""
    data = request.json
    location = data.get('location', 'Unknown Location')
    severity = data.get('severity', 'High')
    confidence = data.get('confidence', 0.25)
    
    alerts = send_emergency_alerts(1, confidence, location, severity)
    
    return jsonify({
        'success': True,
        'alerts': alerts
    })

def send_emergency_alerts(accident_count, confidence, location="Highway 101", severity="High"):
    """Simulate sending emergency alerts"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    police_alert = {
        'type': 'police',
        'status': 'SUCCESS',
        'recipient': 'City Police Station',
        'contact': '+1-911-POLICE',
        'location': location,
        'timestamp': timestamp,
        'confidence': f'{confidence * 100:.1f}%',
        'accidents_detected': accident_count,
        'response_time': '5-7 minutes'
    }
    
    hospital_alert = {
        'type': 'hospital',
        'status': 'SUCCESS',
        'recipient': 'City General Hospital',
        'contact': '+1-911-AMBULANCE',
        'location': location,
        'timestamp': timestamp,
        'severity': severity,
        'accidents_detected': accident_count,
        'ambulance_dispatched': True,
        'eta': '8-10 minutes'
    }
    
    return [police_alert, hospital_alert]

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get system statistics"""
    return jsonify({
        'total_detections': 0,
        'alerts_sent': 0,
        'uptime': '24/7',
        'model_accuracy': '58.5%',
        'response_time': '< 1s'
    })

@app.route('/api/video_feed')
def video_feed():
    """Video streaming route for live webcam"""
    detector = WebcamDetector(ACCIDENT_MODEL_PATH, 'yolov8n.pt')
    return Response(generate_frames(detector, camera_index=0, confidence=0.25),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    load_models()
    print("🚀 Starting Flask Backend Server...")
    print("📡 API will be available at: http://localhost:5000")
    print("📹 Video stream: http://localhost:5000/api/video_feed")
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
