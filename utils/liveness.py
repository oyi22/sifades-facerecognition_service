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
_session_state = {}

def get_session(user_id):
    if user_id not in _session_state:
        _session_state[user_id] = {
            'frame_counter': 0,
            'frame_history': [],
            'last_result': {
                'challenge_met': False,
                'ear': 0.3,
                'head_ratio': 0.5,
                'face_detected': False,
            }
        }
    return _session_state[user_id]


def reset_session(user_id):
    _session_state.pop(user_id, None)


def get_face_mesh():
    global _face_mesh
    if _face_mesh is None:
        _face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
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
    return float((v1 + v2) / (2.0 * h + 1e-6))


def head_direction_ratio(landmarks, img_w, img_h):
    nose    = landmarks[NOSE_TIP]
    l_cheek = landmarks[LEFT_CHEEK]
    r_cheek = landmarks[RIGHT_CHEEK]
    nose_x    = nose.x    * img_w
    l_cheek_x = l_cheek.x * img_w
    r_cheek_x = r_cheek.x * img_w
    total_width = abs(r_cheek_x - l_cheek_x) + 1e-6
    return float((nose_x - l_cheek_x) / total_width)


def check_texture_on_crop(landmarks, frame_bgr, img_w, img_h):
    xs = [lm.x * img_w for lm in landmarks]
    ys = [lm.y * img_h for lm in landmarks]
    x1 = max(0, int(min(xs)))
    y1 = max(0, int(min(ys)))
    x2 = min(img_w, int(max(xs)))
    y2 = min(img_h, int(max(ys)))
    if x2 - x1 < 20 or y2 - y1 < 20:
        return True
    crop = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    lbb_var = float(np.std(gray.astype(np.float32)))
    return lap_var > 30.0 and lbb_var > 12.0


def detect_screen_artifact(frame_bgr, debug=False):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(np.abs(fshift) + 1)
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    ring_mask = (dist > 30) & (dist < 80)
    ring_energy = float(np.mean(magnitude[ring_mask]))

    THRESHOLD = 9.5
    is_screen = ring_energy > THRESHOLD
    return is_screen, round(ring_energy, 3)


def detect_color_inconsistency(landmarks, frame_bgr, img_w, img_h):
    nose = landmarks[NOSE_TIP]
    cx = int(nose.x * img_w)
    cy = int(nose.y * img_h)
    size = int(img_w * 0.08)
    x1 = max(0, cx - size)
    y1 = max(0, cy - size)
    x2 = min(img_w, cx + size)
    y2 = min(img_h, cy + size)
    if x2 - x1 < 5 or y2 - y1 < 5:
        return False, 0.0
    roi = frame_bgr[y1:y2, x1:x2].astype(np.float32)
    b = np.mean(roi[:, :, 0])
    g = np.mean(roi[:, :, 1])
    r = np.mean(roi[:, :, 2])
    rg_ratio = r / (g + 1e-6)
    rb_ratio = r / (b + 1e-6)
    is_suspicious = not (1.0 < rg_ratio < 1.8 and 1.1 < rb_ratio < 2.6)
    return is_suspicious, round(rg_ratio, 3)


def detect_temporal_flicker(sess, frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    corners = [
        gray[0:30, 0:30],
        gray[0:30, w - 30:w],
        gray[h - 30:h, 0:30],
        gray[h - 30:h, w - 30:w],
    ]
    bg_mean = float(np.mean([c.mean() for c in corners]))
    sess['frame_history'].append(bg_mean)
    if len(sess['frame_history']) > 8:
        sess['frame_history'].pop(0)
    if len(sess['frame_history']) < 4:
        return False, 0.0
    flicker = float(np.std(sess['frame_history']))
    is_flickering = flicker > 6.0
    return is_flickering, round(flicker, 3)


def analyze_liveness(frame_bgr, challenge, user_id):
    sess = get_session(user_id)

    if frame_bgr is None or frame_bgr.size == 0:
        result = {'challenge_met': False, 'ear': None, 'head_ratio': None, 'face_detected': False}
        sess['last_result'] = result
        return result

    sess['frame_counter'] += 1
    if sess['frame_counter'] % 2 != 0:
        return sess['last_result']

    mesh    = get_face_mesh()
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w    = frame_bgr.shape[:2]

    results = mesh.process(img_rgb)

    if not results.multi_face_landmarks:
        result = {'challenge_met': False, 'ear': None, 'head_ratio': None, 'face_detected': False}
        sess['last_result'] = result
        return result

    lm = results.multi_face_landmarks[0].landmark

    ear_left   = eye_aspect_ratio(lm, LEFT_EYE,  w, h)
    ear_right  = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
    ear_avg    = float((ear_left + ear_right) / 2.0)
    head_ratio = float(head_direction_ratio(lm, w, h))

    texture_ok          = check_texture_on_crop(lm, frame_bgr, w, h)
    is_screen, ring_e    = detect_screen_artifact(frame_bgr)
    is_color_sus, rg_r   = detect_color_inconsistency(lm, frame_bgr, w, h)
    is_flicker, flick_v  = detect_temporal_flicker(sess, frame_bgr)

    is_real = bool(texture_ok) and not is_screen and not is_color_sus and not is_flicker

    print(
        f"[LIVENESS] challenge={challenge} head_ratio={head_ratio:.3f} ear={ear_avg:.3f} "
        f"texture={texture_ok} screen={is_screen}({ring_e}) color_sus={is_color_sus}({rg_r}) "
        f"flicker={is_flicker}({flick_v}) -> is_real={is_real}"
    )
 
    if challenge == 'blink':
        challenge_met = bool(ear_avg < 0.22) and is_real
    elif challenge == 'head_left':
        challenge_met = bool(head_ratio > 0.58) and is_real    
    elif challenge == 'head_right':
        challenge_met = bool(head_ratio < 0.42) and is_real    
    else:
        challenge_met = False

    result = {
        'challenge_met': bool(challenge_met),
        'ear':           round(ear_avg, 4),
        'head_ratio':    round(head_ratio, 4),
        'face_detected': True,
    }
    sess['last_result'] = result
    return result