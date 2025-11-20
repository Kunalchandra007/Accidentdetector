"""
Real-time Webcam Detection with Motion-based Crash Detection
Combines YOLO detection with motion analysis
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# Parameters
THRESHOLD_DIST = 40
OVERLAP_THRESHOLD = 0.2
SPEED_DROP_THRESHOLD = 0.6

class WebcamDetector:
    def __init__(self, accident_model_path, car_model_path='yolov8n.pt'):
        self.accident_model = None
        self.car_model = None
        
        # Load models
        if Path(accident_model_path).exists():
            self.accident_model = YOLO(accident_model_path)
            print("✅ Accident model loaded")
        
        try:
            self.car_model = YOLO(car_model_path)
            print("✅ Car detection model loaded")
        except:
            print("⚠️ Car model not loaded")
        
        # Motion tracking
        self.prev_gray = None
        self.prev_centers = []
        self.prev_speeds = []
        
    def box_overlap(self, b1, b2):
        """Calculate IoU between two boxes"""
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        area1 = w1 * h1
        area2 = w2 * h2
        
        if area1 + area2 == 0:
            return 0
        return inter_area / (area1 + area2 - inter_area)
    
    def detect_crash_between_vehicles(self, vehicle_boxes):
        """Detect crashes between detected vehicles only"""
        if len(vehicle_boxes) < 2:
            return False
        
        # Check for overlapping vehicles
        for i in range(len(vehicle_boxes)):
            for j in range(i+1, len(vehicle_boxes)):
                x1, y1, x2_1, y2_1 = vehicle_boxes[i]
                x2, y2, x2_2, y2_2 = vehicle_boxes[j]
                
                # Convert to (x, y, w, h) format
                b1 = (x1, y1, x2_1 - x1, y2_1 - y1)
                b2 = (x2, y2, x2_2 - x2, y2_2 - y2)
                
                overlap = self.box_overlap(b1, b2)
                if overlap > OVERLAP_THRESHOLD:
                    return True
        
        return False
    
    def detect_frame(self, frame, confidence=0.25):
        """Detect vehicles and accidents - ONLY track vehicles, not random objects"""
        frame_copy = frame.copy()
        
        vehicle_count = 0
        accident_count = 0
        vehicle_boxes = []
        
        # 1. Detect vehicles with YOLO (ONLY CARS)
        if self.car_model:
            car_results = self.car_model.predict(
                frame, 
                conf=confidence, 
                verbose=False, 
                classes=[2, 3, 5, 7]  # car, motorcycle, bus, truck ONLY
            )
            
            for box in car_results[0].boxes:
                bbox = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, bbox)
                vehicle_boxes.append((x1, y1, x2, y2))
                
                # Draw green box for vehicles
                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f'{self.car_model.names[int(box.cls[0])]}'
                cv2.putText(frame_copy, label, (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                vehicle_count += 1
        
        # 2. Detect accidents with trained model
        if self.accident_model:
            acc_results = self.accident_model.predict(frame, conf=confidence, verbose=False)
            
            for box in acc_results[0].boxes:
                bbox = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, bbox)
                
                # Draw red box for accidents
                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame_copy, 'ACCIDENT!', (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                accident_count += 1
        
        # 3. Check for crashes between detected vehicles ONLY
        vehicle_crash = self.detect_crash_between_vehicles(vehicle_boxes)
        
        # Add info overlay
        info_y = 30
        cv2.putText(frame_copy, f'Vehicles: {vehicle_count}', (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame_copy, f'Vehicles: {vehicle_count}', (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        
        info_y += 30
        cv2.putText(frame_copy, f'Accidents: {accident_count}', (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame_copy, f'Accidents: {accident_count}', (10, info_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
        
        # If vehicles are overlapping, it's a crash
        if vehicle_crash:
            cv2.putText(frame_copy, 'VEHICLE COLLISION!', (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            accident_count += 1
        
        return frame_copy, vehicle_count, accident_count, vehicle_crash

def generate_frames(detector, camera_index=0, confidence=0.25):
    """Generator function for video streaming"""
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Detect
        processed_frame, vehicle_count, accident_count, motion_crash = detector.detect_frame(frame, confidence)
        
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    cap.release()
