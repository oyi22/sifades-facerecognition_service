import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

NOSE_TIP    = 1
LEFT_CHEEK  = 234
RIGHT_CHEEK = 454

_face_mesh = None


def get_face_mesh():
    global _face_mesh
    if _face_mesh is None:
        _face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    return _face_mesh


def eye_aspect_ratio(landmarks, eye_indices, img_w, img_h):
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append((lm.x * img_w, lm.y * img_h))

    v1 = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    v2 = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    h  = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))

    ear = (v1 + v2) / (2.0 * h + 1e-6)
    return float(ear)   


def head_direction_ratio(landmarks, img_w, img_h):
    nose    = landmarks[NOSE_TIP]
    l_cheek = landmarks[LEFT_CHEEK]
    r_cheek = landmarks[RIGHT_CHEEK]

    nose_x    = nose.x    * img_w
    l_cheek_x = l_cheek.x * img_w
    r_cheek_x = r_cheek.x * img_w

    total_width = abs(r_cheek_x - l_cheek_x) + 1e-6
    ratio = (nose_x - l_cheek_x) / total_width
    return float(ratio)  

def analyze_liveness(frame_bgr, challenge):
    mesh   = get_face_mesh()
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w   = frame_bgr.shape[:2]

    results = mesh.process(img_rgb)

    if not results.multi_face_landmarks:
        return {
            'challenge_met': False,
            'ear': None,
            'head_ratio':    None,
            'face_detected': False
        }

    lm = results.multi_face_landmarks[0].landmark

    ear_left  = eye_aspect_ratio(lm, LEFT_EYE,  w, h)
    ear_right = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
    ear_avg   = float((ear_left + ear_right) / 2.0)

    head_ratio = float(head_direction_ratio(lm, w, h))

    if challenge == 'blink':
        challenge_met = bool(ear_avg < 0.25)       
    elif challenge == 'head_left':
        challenge_met = bool(head_ratio < 0.42)      
    elif challenge == 'head_right':
        challenge_met = bool(head_ratio > 0.58)      
    else:
        challenge_met = False

    return {
        'challenge_met': challenge_met,              
        'ear':           round(ear_avg, 4),          
        'head_ratio':    round(head_ratio, 4),       
        'face_detected': True                        
    }