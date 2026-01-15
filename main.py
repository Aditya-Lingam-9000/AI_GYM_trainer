import cv2
import numpy as np
from ultralytics import YOLO
import time

# 1. Load the "Nano" model (Fastest for CPU)
model = YOLO('yolov8n-pose.pt') 

# 2. Setup Webcam
cap = cv2.VideoCapture(0)

# OPTIMIZATION: Lower resolution to 640x480 for higher FPS on CPU
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 360)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# 3. State Variables
counter = 0 
stage = None
p_time = 0 # Previous time for FPS calculation

def calculate_angle(a, b, c):
    """Calculates angle between shoulder(a), elbow(b), wrist(c)"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360-angle
    return angle

print("Starting App... Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame for mirror effect
    frame = cv2.flip(frame, 1)

    # 4. Run Inference
    # conf=0.5: Only detect if 50% sure (reduces jitter)
    results = model(frame, verbose=False, conf=0.5)
    
    try:
        # Get keypoints for first person
        keypoints = results[0].keypoints.data[0]
        
        # Extract Raw Coordinates (Indices: 6,8,10 for Right Arm)
        shoulder_raw = keypoints[6][:2].cpu().numpy()
        elbow_raw = keypoints[8][:2].cpu().numpy()
        wrist_raw = keypoints[10][:2].cpu().numpy()
        
        # Convert to Integers for Drawing
        sh_pt = (int(shoulder_raw[0]), int(shoulder_raw[1]))
        el_pt = (int(elbow_raw[0]), int(elbow_raw[1]))
        wr_pt = (int(wrist_raw[0]), int(wrist_raw[1]))
        
        # Calculate Angle
        angle = calculate_angle(shoulder_raw, elbow_raw, wrist_raw)
        
        # --- LOGIC ---
        if angle > 160:
            stage = "down"
        if angle < 30 and stage == 'down':
            stage = "up"
            counter += 1
        
        # --- DRAWING SKELETON ---
        # Yellow Lines (Thickness 4)
        cv2.line(frame, sh_pt, el_pt, (0, 255, 255), 4)
        cv2.line(frame, el_pt, wr_pt, (0, 255, 255), 4)
        
        # Magenta Points (Radius 6)
        cv2.circle(frame, sh_pt, 6, (255, 0, 255), -1)
        cv2.circle(frame, el_pt, 6, (255, 0, 255), -1)
        cv2.circle(frame, wr_pt, 6, (255, 0, 255), -1)
        
        # Angle Text
        cv2.putText(frame, str(int(angle)), el_pt, 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            
    except:
        pass
    
    # --- DRAW UI ---
    # Scoreboard Box
    cv2.rectangle(frame, (0,0), (225,73), (245,117,16), -1)
    
    # Rep Data
    cv2.putText(frame, 'REPS', (15,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
    cv2.putText(frame, str(counter), (10,60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2, cv2.LINE_AA)
    
    # Stage Data
    cv2.putText(frame, 'STAGE', (65,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
    cv2.putText(frame, str(stage), (60,60), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 2, cv2.LINE_AA)
    
    # --- CALCULATE & DRAW FPS ---
    c_time = time.time()
    fps = 1 / (c_time - p_time)
    p_time = c_time
    
    # Draw FPS in Top-Right Corner
    cv2.putText(frame, f"FPS: {int(fps)}", (500, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Show Window
    cv2.imshow('AI Personal Trainer', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()