import cv2
import numpy as np
import mediapipe as mp

mp_face_detection = mp.solutions.face_detection
_detector = None


def get_detector():
    global _detector
    if _detector is None:
        _detector = mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.6
        )
        print("[FaceDetect] MediaPipe FaceDetection loaded")
    return _detector


def detect_face(frame_bgr: np.ndarray) -> dict:
    """
    Input  : full frame BGR dari webcam
    Output : {
        detected   : bool,
        bbox       : [x1, y1, x2, y2] atau None,
        confidence : float,
        cropped    : crop BGR wajah untuk MediaPipe FaceMesh (liveness)
    }
    """
    detector = get_detector()
    img_rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w     = frame_bgr.shape[:2]

    results  = detector.process(img_rgb)

    if not results.detections:
        return {
            'detected':   False,
            'bbox':       None,
            'confidence': 0.0,
            'cropped':    None
        }

    best = max(results.detections, key=lambda d: d.score[0])
    conf = float(best.score[0])

    bb = best.location_data.relative_bounding_box
    x1 = max(0, int(bb.xmin * w))
    y1 = max(0, int(bb.ymin * h))
    x2 = min(w, int((bb.xmin + bb.width)  * w))
    y2 = min(h, int((bb.ymin + bb.height) * h))

    cropped = frame_bgr[y1:y2, x1:x2]

    return {
        'detected':   True,
        'bbox':       [x1, y1, x2, y2],
        'confidence': round(conf, 4),
        'cropped':    cropped if cropped.size > 0 else frame_bgr
    }