import streamlit as st
import cv2
from ultralytics import YOLO
import supervision as sv
from supervision.geometry.core import Point
import math
import tempfile

st.set_page_config(page_title="Multi-Object Tracking", layout="wide")

st.title("🚦 Multi-Object Tracking, Counting & Speed Estimation")

# --- Video Upload ---
video_file = st.file_uploader("Upload a video", type=["mp4", "mov"])

if video_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    video_path = tfile.name

    cap = cv2.VideoCapture(video_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    # Load YOLOv8
    model = YOLO("yolov8n.pt")
    tracker = sv.ByteTrack()

    # Line settings
    line_start_x = st.slider("Line Start X", 0, 1280, 100)
    line_start_y = st.slider("Line Start Y", 0, 720, 300)
    line_end_x = st.slider("Line End X", 0, 1280, 800)
    line_end_y = st.slider("Line End Y", 0, 720, 300)

    line_counter = sv.LineZone(
        start=Point(line_start_x, line_start_y),
        end=Point(line_end_x, line_end_y)
    )

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    line_annotator = sv.LineZoneAnnotator()
    previous_positions = {}
    PIXEL_TO_METER = 0.05

    stframe = st.empty()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        detections = sv.Detections.from_ultralytics(results)

        tracked_objects = tracker.update_with_detections(detections)
        line_counter.trigger(tracked_objects)

        speeds = []
        for i, tracker_id in enumerate(tracked_objects.tracker_id):
            x1, y1, x2, y2 = tracked_objects.xyxy[i]
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            if tracker_id in previous_positions:
                prev_cx, prev_cy = previous_positions[tracker_id]
                distance_pixels = math.sqrt((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2)
                distance_meters = distance_pixels * PIXEL_TO_METER
                speed = distance_meters * fps
                speeds.append(int(speed))
            else:
                speeds.append(0)

            previous_positions[tracker_id] = (cx, cy)

        labels = [
            f"ID {tid} | {spd} m/s" for tid, spd in zip(tracked_objects.tracker_id, speeds)
        ]

        frame = box_annotator.annotate(frame, tracked_objects)
        frame = label_annotator.annotate(frame, tracked_objects, labels)
        frame = line_annotator.annotate(frame, line_counter)

        # Convert BGR → RGB for Streamlit
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stframe.image(frame, channels="RGB")
    
    cap.release()