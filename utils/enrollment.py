import cv2
import numpy as np
import json
from utils.recognition import init_face_app, get_db_connection


def extract_embeddings_from_video(
    video_path: str,
    target_frames: int = 20
) -> list[list[float]]:
    app = init_face_app()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Tidak bisa membuka video")

    fps_raw = cap.get(cv2.CAP_PROP_FPS)
    fps = fps_raw if 5 <= fps_raw <= 60 else 25.0

    total_frames_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames_meta <= 0 or total_frames_meta > 100000:
        total_frames_meta = 0  

    print(f"[DEBUG] fps_raw={fps_raw}, fps_used={fps}, total_frames_meta={total_frames_meta}")

    embeddings: list[list[float]] = []
    frame_idx = 0
    read_count = 0

    if total_frames_meta > 0:
        max_frames = min(total_frames_meta, int(fps * 16))
    else:
        max_frames = int(fps * 16)
    interval = max(1, max_frames // target_frames)

    print(f"[DEBUG] max_frames={max_frames}, interval={interval}")

    while cap.isOpened() and len(embeddings) < target_frames:
        ret, frame = cap.read()
        if not ret:
            print(f"[DEBUG] cap.read() berhenti di read_count={read_count}")
            break

        read_count += 1

        if (read_count % interval) != 0:
            continue

        if frame_idx >= max_frames:
            break

        frame_idx += 1
 
        faces = app.get(frame)
        print(f"[DEBUG] Frame ke-{frame_idx} (read #{read_count}), faces_terdeteksi={len(faces)}")

        if len(faces) == 1:
            emb = faces[0].embedding.astype(np.float32)
            norm = np.linalg.norm(emb)
            if norm > 0:
                embeddings.append((emb / norm).tolist())

    cap.release()
    print(f"[DEBUG] Total frame dibaca: {read_count}, Total embeddings valid: {len(embeddings)}")
    return embeddings


def save_embeddings_to_db(
    user_id: int,
    embeddings: list[list[float]]
) -> int:
    conn = get_db_connection()
    saved = 0

    try:
        with conn.cursor() as cur:
            for emb in embeddings:
                cur.execute(
                    "INSERT INTO embedding "
                    "(user_id, face_embeddings, created_at, updated_at) "
                    "VALUES (%s, %s, NOW(), NOW())",
                    (user_id, json.dumps(emb))
                )
                saved += 1

        conn.commit()

    finally:
        conn.close()

    return saved