import cv2
import numpy as np
import json
import tempfile
import os
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
 
from utils.recognition import init_face_app, get_db_connection

router = APIRouter(prefix="/api/enrollment", tags=["enrollment"])


def extract_embeddings_from_video(
    video_path: str,
    target_frames: int = 20
) -> list[list[float]]:
    app = init_face_app()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Tidak bisa membuka video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0

    embeddings: list[list[float]] = []
    frame_idx  = 0
    read_count = 0
    max_frames = int(fps * 16)    
    interval   = max(1, max_frames // target_frames)

    while cap.isOpened() and len(embeddings) < target_frames:
        ret, frame = cap.read()
        if not ret:
            break

        read_count += 1
 
        if (read_count % interval) != 0:
            continue
 
        if frame_idx >= max_frames:
            break

        frame_idx += 1

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces   = app.get(img_rgb)

        if len(faces) == 1:
            emb = faces[0].normed_embedding.astype(np.float32)
            embeddings.append(emb.tolist())

    cap.release()
    return embeddings


def save_embeddings_to_db(user_id: int, embeddings: list[list[float]]) -> int:
  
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


@router.post("/process")
async def process_enrollment(
    video  : UploadFile = File(...),
    user_id: int        = Form(...),
): 
    allowed = {
        "video/webm",
        "video/mp4",
        "video/x-matroska",
        "application/octet-stream"   
    }
    if video.content_type not in allowed:
        raise HTTPException(
            status_code=415,
            detail=f"Tipe file tidak didukung: {video.content_type}"
        )
 
    suffix = Path(video.filename or "enrollment.webm").suffix or ".webm"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await video.read())
            tmp_path = tmp.name
 
        embeddings = extract_embeddings_from_video(tmp_path, target_frames=20)

        if len(embeddings) < 5:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Hanya berhasil ekstrak {len(embeddings)} embedding, "
                    "minimal butuh 5. "
                    "Pastikan wajah terlihat jelas dan pencahayaan cukup."
                )
            ) 
        
        saved = save_embeddings_to_db(user_id, embeddings)

        return {
            "success"         : True,
            "embeddings_saved": saved,
            "message"         : (
                f"Berhasil generate dan simpan {saved} embeddings "
                f"untuk user_id {user_id}"
            ),
        }

    except HTTPException:
        raise  

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error saat proses video: {str(e)}"
        )

    finally: 
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)