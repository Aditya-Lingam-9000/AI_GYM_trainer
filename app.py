import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO
import time

# 1. Load Model
model = YOLO('yolov8n-pose.pt')

# 2. Global Variables
COUNTER = 0
STAGE = None
PREV_TIME = 0

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0: angle = 360-angle
    return angle

def process_frame(frame):
    global COUNTER, STAGE, PREV_TIME
    
    if frame is None: return None

    # --- OPTIMIZATION 1: RESIZE INPUT ---
    # Processing 1080p video on CPU is too slow. 
    # Resize to 480x360 (Standard Definition) -> 4x Faster
    frame = cv2.resize(frame, (480, 360))

    frame = cv2.flip(frame, 1)

    # --- FPS CALCULATION ---
    curr_time = time.time()
    if PREV_TIME == 0: fps = 0
    else: fps = 1 / (curr_time - PREV_TIME)
    PREV_TIME = curr_time

    # --- OPTIMIZATION 2: REDUCE MODEL SIZE ---
    # imgsz=320 makes the AI "look" at a smaller version of the image.
    # It is much faster but slightly less accurate (fine for big movements like curls).
    results = model(frame, verbose=False, conf=0.5, imgsz=320)
    
    try:
        keypoints = results[0].keypoints.data[0]
        shoulder = keypoints[6][:2].cpu().numpy()
        elbow = keypoints[8][:2].cpu().numpy()
        wrist = keypoints[10][:2].cpu().numpy()
        
        # Draw integers
        sh_pt = (int(shoulder[0]), int(shoulder[1]))
        el_pt = (int(elbow[0]), int(elbow[1]))
        wr_pt = (int(wrist[0]), int(wrist[1]))
        
        angle = calculate_angle(shoulder, elbow, wrist)
        
        if angle > 160: STAGE = "down"
        if angle < 30 and STAGE == 'down':
            STAGE = "up"
            COUNTER += 1

        # Visualization (Simplified for speed)
        cv2.line(frame, sh_pt, el_pt, (0, 255, 255), 3)
        cv2.line(frame, el_pt, wr_pt, (0, 255, 255), 3)
        cv2.circle(frame, sh_pt, 5, (255, 0, 255), -1)
        cv2.circle(frame, el_pt, 5, (255, 0, 255), -1)
        cv2.circle(frame, wr_pt, 5, (255, 0, 255), -1)
        cv2.putText(frame, str(int(angle)), el_pt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # UI
        cv2.rectangle(frame, (0,0), (180,60), (245,117,16), -1)
        cv2.putText(frame, f'REPS: {COUNTER}', (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        # Stage Data
        cv2.putText(frame, f'STAGE: {STAGE}', (65,60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1, cv2.LINE_AA)
        
    except:
        pass

    cv2.putText(frame, f"FPS: {int(fps)}", (350, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
    return frame

interface = gr.Interface(
    fn=process_frame,
    inputs=gr.Image(sources=["webcam"], streaming=True),
    outputs="image",
    live=True,
    title="Optimized AI Trainer (Fast Mode)"
)

if __name__ == "__main__":
    interface.launch(share=True,debug=True)