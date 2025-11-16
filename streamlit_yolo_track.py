import cv2
import numpy as np
import time
from deep_sort.utils.parser import get_config
from deep_sort.deep_sort import DeepSort
from ultralytics import YOLO

def main():
    # Initialize video capture and output
    cap = cv2.VideoCapture('/home/bhush/Deepsort_yolov8/Tracking-and-counting-Using-YOLOv8-and-DeepSORT/demo.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    out = cv2.VideoWriter('/home/bhush/Deepsort_yolov8/Tracking-and-counting-Using-YOLOv8-and-DeepSORT/output.mp4', fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

    # Initialize DeepSORT tracker
    deep_sort_weights = 'deep_sort/deep/checkpoint/ckpt.t7'
    tracker = DeepSort(model_path=deep_sort_weights, max_age=70)

    # Load YOLO model
    model = YOLO("/home/bhush/wood_log/best.pt")  # Load the pretrained model

    # Variables for FPS calculation
    counter, elapsed = 0, 0
    start_time = time.perf_counter()
    unique_track_ids = set()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        og_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = og_frame.copy()

        # Perform object detection
        results = model(frame, device=0)

        bboxes, confs, classes = [], [], []
        class_names = ['stack']
        for result in results:
            boxes = result.boxes
            cls = boxes.cls.tolist()
            xyxy = boxes.xyxy
            conf = boxes.conf

            for i, class_index in enumerate(cls):
                if class_names[int(class_index)] == 'stack':
                    # Convert bounding boxes from [x1, y1, x2, y2] to [x, y, width, height]
                    x1, y1, x2, y2 = xyxy[i].detach().cpu().numpy()
                    bboxes.append([x1, y1, x2 - x1, y2 - y1])
                    confs.append(conf[i].detach().cpu().numpy())
                    classes.append(class_index)

        # Apply Non-Maximum Suppression (NMS)
        if bboxes:
            bboxes = np.array(bboxes)
            confs = np.array(confs)
            indices = cv2.dnn.NMSBoxes(bboxes.tolist(), confs.tolist(), score_threshold=0.5, nms_threshold=0.4)
            if len(indices) > 0:
                indices = indices.flatten()
                bboxes = bboxes[indices]
                confs = confs[indices]
                classes = [classes[i] for i in indices]

        # Update tracker
        tracks = tracker.update(bboxes, confs, og_frame)

        # Process tracking results
        for track in tracker.tracker.tracks:
            track_id = track.track_id
            x1, y1, x2, y2 = track.to_tlbr()
            w = x2 - x1
            h = y2 - y1

            # Set color values for red, blue, and green
            color = (0, 255, 0) if track_id % 3 == 0 else (255, 0, 0) if track_id % 3 == 1 else (0, 0, 255)
            cv2.rectangle(og_frame, (int(x1), int(y1)), (int(x1 + w), int(y1 + h)), color, 2)
            cv2.putText(og_frame, f"stack-{track_id}", (int(x1) + 10, int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            unique_track_ids.add(track_id)

        # Update wood count
        wood_count = len(unique_track_ids)

        # Update FPS
        current_time = time.perf_counter()
        elapsed = (current_time - start_time)
        counter += 1
        if elapsed > 1:
            fps = counter / elapsed
            counter = 0
            start_time = current_time

        # Draw wood count on frame
        cv2.putText(og_frame, f"Wood Count: {wood_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # Write the frame to the output video file
        out.write(cv2.cvtColor(og_frame, cv2.COLOR_RGB2BGR))

        # Show the frame
        cv2.imshow("Video", og_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
