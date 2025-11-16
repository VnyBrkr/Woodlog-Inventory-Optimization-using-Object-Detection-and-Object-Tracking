import cv2
import numpy as np
import tempfile
import streamlit as st
from ultralytics import YOLO
from deep_sort.utils.parser import get_config
from deep_sort.deep_sort import DeepSort
import time

def xyxy_to_xywh(bbox_xyxy):
    """Convert bounding box from xyxy format to xywh format."""
    x1, y1, x2, y2 = bbox_xyxy
    x = (x1 + x2) / 2.0
    y = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    return [x, y, w, h]

def process_video(video_path, model_path, deep_sort_weights, output_file_path):
    # Load YOLOv8 model
    model = YOLO(model_path)
    
    # Initialize DeepSORT tracker
    tracker = DeepSort(model_path=deep_sort_weights, max_age=30, n_init=3)
    
    # Load video
    cap = cv2.VideoCapture(video_path)
    
    # Initialize video output
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    out = cv2.VideoWriter(output_file_path, fourcc, cap.get(cv2.CAP_PROP_FPS), (int(cap.get(3)), int(cap.get(4))))

    ret = True

    # Dictionary to store the last frame of each wood stack ID
    wood_stacks = {}
    unique_track_ids = set()

    # Variables for FPS calculation
    counter, fps, elapsed = 0, 0, 0
    start_time = time.perf_counter()

    while ret:
        ret, frame = cap.read()
        
        if ret:
            # Convert frame to RGB
            og_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = og_frame.copy()

            # Perform object detection
            results = model(frame, device='cpu')
            
            bboxes, confs, classes = [], [], []
            for result in results:
                boxes = result.boxes
                cls = boxes.cls.tolist()
                xyxy = boxes.xyxy
                conf = boxes.conf
                
                for i, class_index in enumerate(cls):
                    # Assuming the class of interest is 'stack'
                    if class_index == 0:  # Adjust class_index based on your model
                        bboxes.append(xyxy_to_xywh(xyxy[i].detach().cpu().numpy()))
                        confs.append(conf[i].detach().cpu().numpy())
                        classes.append(class_index)
            
            # Apply Non-Maximum Suppression (NMS) with tuned parameters
            if bboxes:
                bboxes = np.array(bboxes)
                confs = np.array(confs)
                indices = cv2.dnn.NMSBoxes(bboxes.tolist(), confs.tolist(), score_threshold=0.6, nms_threshold=0.5)
                if len(indices) > 0:
                    indices = indices.flatten()
                    bboxes = bboxes[indices]
                    confs = confs[indices]
                    classes = [classes[i] for i in indices]
            
            # Update tracker
            if len(bboxes) > 0:
                bboxes = np.array(bboxes)
            else:
                bboxes = np.empty((0, 4))
            
            tracks = tracker.update(bboxes, confs, og_frame)

            for track in tracker.tracker.tracks:
                track_id = track.track_id
                x1, y1, x2, y2 = track.to_tlbr()
                w = x2 - x1
                h = y2 - y1

                # Set color values for red, blue, and green
                red_color = (0, 0, 255)  # (B, G, R)
                blue_color = (255, 0, 0)  # (B, G, R)
                green_color = (0, 255, 0)  # (B, G, R)

                # Determine color based on track_id
                color_id = track_id % 3
                color = red_color if color_id == 0 else blue_color if color_id == 1 else green_color

                cv2.rectangle(og_frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color, 2)
                text_color = (0, 0, 0)  # Black color for text
                cv2.putText(og_frame, f"stack-{track_id}", (int(x1) + 10, int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

                # Add the track_id to the set of unique track IDs
                unique_track_ids.add(track_id)

            # Update the wood count
            wood_count = len(unique_track_ids)

            # Update FPS and place on frame
            current_time = time.perf_counter()
            elapsed = (current_time - start_time)
            counter += 1
            if elapsed > 1:
                fps = counter / elapsed
                counter = 0
                start_time = current_time

            # Draw wood count and FPS on frame
            cv2.putText(og_frame, f"Wood Count: {wood_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(og_frame, f"FPS: {fps:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

            # Write the frame to the output video file
            out.write(cv2.cvtColor(og_frame, cv2.COLOR_RGB2BGR))

    cap.release()
    out.release()

    return output_file_path

def main():
    st.title('Wood Stack Inventory Optimization using FIFO (First-In-First-Out)')

    model_path = st.text_input('Enter the path to the YOLO model', r"C:\Users\vinay\Downloads\best_weights.pt")
    deep_sort_weights = st.text_input('Enter the path to the DeepSORT weights', r"C:\1. Micro storage\360DIGI\Research_Publication\Code\deploy-20240629T045839Z-001\deploy\Tracking-and-counting-Using-YOLOv8-and-DeepSORT\deep_sort\deep\checkpoint\ckpt.t7")
    uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov", "mkv"])
    output_path = st.text_input('Enter the path to save the output video', r"C:\1. Micro storage\360DIGI\Research_Publication\Code\deploy-20240629T045839Z-001\deploy\o5.mp4")

    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        st.video(uploaded_file)

        if st.button('Process Video'):
            output_path = process_video(tfile.name, model_path, deep_sort_weights, output_path)
            
            st.success('Video processed and saved successfully!')

            st.video(output_path)

if __name__ == "__main__":
    main()
