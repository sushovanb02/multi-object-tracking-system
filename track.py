import cv2
from ultralytics import YOLO
import supervision as sv
from supervision.geometry.core import Point
import math

# Load model
model = YOLO("yolov8n.pt")

# Initialize tracker
tracker = sv.ByteTrack()

# Define line
line_start = Point(100, 300)
line_end = Point(800, 300)

# Initialize line counter
line_counter = sv.LineZone(start=line_start, end=line_end)

# Annotators
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()
line_annotator = sv.LineZoneAnnotator()

# Speed estimation storage
previous_positions = {}
PIXEL_TO_METER = 0.03

# Open video
cap = cv2.VideoCapture("video.mp4")

# Get FPS (important for speed)
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30  # fallback

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Detection
    results = model(frame)[0]
    detections = sv.Detections.from_ultralytics(results)

    # Tracking
    tracked_objects = tracker.update_with_detections(detections)

    # Update line counter
    line_counter.trigger(tracked_objects)

    # --- SPEED ESTIMATION ---
    speeds = []

    for i, tracker_id in enumerate(tracked_objects.tracker_id):
        x1, y1, x2, y2 = tracked_objects.xyxy[i]

        # Compute center
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        if tracker_id in previous_positions:
            prev_cx, prev_cy = previous_positions[tracker_id]

            # Distance in pixels
            distance_pixels = math.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)

            # Convert to meters
            distance_meters = distance_pixels * PIXEL_TO_METER

            # Speed (m/s)
            speed = distance_meters * fps

            speeds.append(int(speed))
        else:
            speeds.append(0)

        # Update position
        previous_positions[tracker_id] = (cx, cy)

    # Labels with speed
    labels = [
        f"ID {tracker_id} | {speed} m/s"
        for tracker_id, speed in zip(tracked_objects.tracker_id, speeds)
    ]

    # Draw everything
    frame = box_annotator.annotate(frame, tracked_objects)
    frame = label_annotator.annotate(frame, tracked_objects, labels)
    frame = line_annotator.annotate(frame, line_counter)

    # Show
    cv2.imshow("Tracking + Counting + Speed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()