import cv2
from ultralytics import YOLO

def detect_and_track():
    model = YOLO("yolov8n.pt")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while cap.isOpened():
        success, frame = cap.read()
        
        if success:
            results = model.track(frame, persist=True)
            
            annotated_frame = results[0].plot()
            
            cv2.imshow("YOLOv8 Real-Time Detection & Tracking", annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        else:
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_and_track()
