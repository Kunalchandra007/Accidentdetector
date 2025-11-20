"""
Accident Detection Model - Demo Script
This script demonstrates how to use the trained YOLOv8 model for accident detection
"""

from ultralytics import YOLO
import cv2
from pathlib import Path

def main():
    print("=" * 60)
    print("Accident Detection Model - Demo")
    print("=" * 60)
    
    # Load the trained model
    model_path = "runs/detect/train/weights/best.pt"
    print(f"\n1. Loading model from: {model_path}")
    model = YOLO(model_path)
    
    # Model information
    print(f"   Model loaded successfully!")
    print(f"   Model type: YOLOv8")
    print(f"   Classes: {model.names}")
    
    # Run validation
    print("\n2. Running validation on validation dataset...")
    results = model.val(data="data.yaml")
    print(f"   Validation mAP50: {results.box.map50:.3f}")
    print(f"   Validation mAP50-95: {results.box.map:.3f}")
    
    # Run predictions on test images
    print("\n3. Running predictions on test images...")
    test_images = Path("data/test/images")
    
    # Predict on a few sample images
    sample_images = list(test_images.glob("*.jpg"))[:5]
    
    for img_path in sample_images:
        results = model.predict(
            source=str(img_path),
            conf=0.25,
            save=True,
            verbose=False
        )
        
        # Count detections
        detections = len(results[0].boxes)
        if detections > 0:
            print(f"   ✓ {img_path.name}: {detections} accident(s) detected")
        else:
            print(f"   ○ {img_path.name}: No accidents detected")
    
    print(f"\n4. Results saved to: runs/detect/predict*/")
    
    print("\n" + "=" * 60)
    print("Demo completed successfully!")
    print("=" * 60)
    
    # Print usage instructions
    print("\nUsage Instructions:")
    print("-" * 60)
    print("1. Validate model:")
    print("   yolo task=detect mode=val model=runs/detect/train/weights/best.pt data=data.yaml")
    print("\n2. Predict on images:")
    print("   yolo task=detect mode=predict model=runs/detect/train/weights/best.pt source=path/to/image.jpg")
    print("\n3. Predict on video:")
    print("   yolo task=detect mode=predict model=runs/detect/train/weights/best.pt source=path/to/video.mp4")
    print("\n4. Use in Python:")
    print("   from ultralytics import YOLO")
    print("   model = YOLO('runs/detect/train/weights/best.pt')")
    print("   results = model.predict('image.jpg')")
    print("-" * 60)

if __name__ == "__main__":
    main()
