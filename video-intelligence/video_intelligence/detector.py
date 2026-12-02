"""YOLOv8 video sampling and timestamped object tracking."""

import os
from pathlib import Path
from typing import Any

from .events import format_timestamp

MAX_DURATION_SECONDS = int(os.getenv("FRAME_MAX_DURATION_SECONDS", "600"))
MAX_SAMPLED_FRAMES = 600
MAX_EVENTS = 200


class InvalidVideoError(ValueError):
    """Raised when the uploaded file cannot be safely decoded as video."""


def analyze_video(video_path: str | Path) -> list[dict[str, Any]]:
    """Track objects at about one frame per second and return event summaries."""
    import cv2
    from ultralytics import YOLO

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise InvalidVideoError("The uploaded file is not a readable video.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count <= 0:
        capture.release()
        raise InvalidVideoError("The video is missing usable duration or frame information.")

    duration = frame_count / fps
    if duration > MAX_DURATION_SECONDS:
        capture.release()
        raise InvalidVideoError(f"Videos must be {MAX_DURATION_SECONDS // 60} minutes or shorter.")

    stride = max(1, round(fps))
    model = YOLO(os.getenv("YOLO_MODEL", "yolov8n.pt"))
    records: dict[tuple[str, str], dict[str, Any]] = {}
    frame_index = 0
    sampled_frames = 0

    try:
        while sampled_frames < MAX_SAMPLED_FRAMES:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % stride == 0:
                sampled_frames += 1
                timestamp = format_timestamp(frame_index / fps)
                results = model.track(frame, persist=True, verbose=False, conf=0.25)
                for result in results:
                    boxes = result.boxes
                    if boxes is None or boxes.cls is None or boxes.conf is None:
                        continue
                    classes = boxes.cls.int().cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(classes)
                    for class_id, confidence, track_id in zip(classes, confidences, track_ids):
                        label = str(result.names.get(int(class_id), f"object-{class_id}"))
                        identity = str(track_id) if track_id is not None else f"untracked-{timestamp}-{len(records)}"
                        key = (label, identity)
                        if key not in records:
                            records[key] = {
                                "at": timestamp,
                                "label": label,
                                "description": f"Detected {label} at {timestamp}.",
                                "confidence": round(float(confidence), 3),
                            }
                        else:
                            record = records[key]
                            record["confidence"] = max(record["confidence"], round(float(confidence), 3))
                            record["description"] = f"Tracked {label} from {record['at']} through {timestamp}."
            frame_index += 1
    finally:
        capture.release()

    if sampled_frames == 0:
        raise InvalidVideoError("No readable video frames were found.")
    return sorted(records.values(), key=lambda event: (event["at"], event["label"]))[:MAX_EVENTS]
