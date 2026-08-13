import numpy as np
from ultralytics import YOLO

_model = None

def get_detector():
    global _model
    if _model is None:
        _model = YOLO("models/yolo/yolov8n-face.pt")
        print("[FaceDetect] YOLOv8-Pose Model loaded successfully")
    return _model

def detect_face(frame_bgr: np.ndarray) -> dict:
    model = get_detector()
    h, w = frame_bgr.shape[:2]
    results = model(frame_bgr, verbose=False, conf=0.15, imgsz=320)
    if len(results) == 0 or len(results[0].boxes) == 0:
        return {
            'detected': False,
            'bbox': None,
            'confidence': 0.0,
            'cropped': None
        }

    boxes = results[0].boxes
    best_idx = int(np.argmax(boxes.conf.cpu().numpy()))
    conf = float(boxes.conf[best_idx].cpu().numpy())
    xyxy = boxes.xyxy[best_idx].cpu().numpy()
    rx1, ry1, rx2, ry2 = map(float, xyxy)

    box_w = rx2 - rx1
    box_h = ry2 - ry1
    center_x = rx1 + box_w / 2
    center_y = ry1 + box_h / 2
    box_size = max(box_w, box_h) * 1.6   

    used_eye_scale = False

    if results[0].keypoints is not None and len(results[0].keypoints) > 0:
        kp = results[0].keypoints[best_idx].xy[0].cpu().numpy()
        leye, reye = kp[0], kp[1]

        if leye[0] > 0 and leye[1] > 0 and reye[0] > 0 and reye[1] > 0:
            interocular = float(np.linalg.norm(leye - reye))
 
            box_size = interocular * 3.2

            eye_center_x = (leye[0] + reye[0]) / 2
            eye_center_y = (leye[1] + reye[1]) / 2
            center_x = eye_center_x
            center_y = eye_center_y + (box_size * 0.12)
            used_eye_scale = True

    half_size = box_size / 2

    x1 = max(0, int(center_x - half_size))
    y1 = max(0, int(center_y - half_size))
    x2 = min(w, int(center_x + half_size))
    y2 = min(h, int(center_y + half_size))

    cropped = frame_bgr[y1:y2, x1:x2]

    return {
        'detected': True,
        'bbox': [float(x1 / w), float(y1 / h), float(x2 / w), float(y2 / h)],
        'confidence': round(conf, 4),
        'cropped': cropped if cropped.size > 0 else frame_bgr,
        'scaled_by_eyes': used_eye_scale  
    }