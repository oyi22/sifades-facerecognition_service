import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import cv2
import os
import pymysql
import json
from insightface.app import FaceAnalysis

_face_app = None
 
_embedding_cache = {"data": None, "ts": 0}
_CACHE_TTL = 60   

def init_face_app():
    global _face_app
    if _face_app is None:
        _face_app = FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider']
        )
        _face_app.prepare(ctx_id=-1, det_size=(320, 320))   
    return _face_app

def get_db_connection():
    return pymysql.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "3306")),
        user=os.getenv("DB_USERNAME", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_DATABASE", "faceabs"),
        cursorclass=pymysql.cursors.DictCursor,
    )

def load_embeddings_from_db(force: bool = False) -> dict: 
    now = time.time()
    if not force and _embedding_cache["data"] is not None and (now - _embedding_cache["ts"]) < _CACHE_TTL:
        return _embedding_cache["data"]

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT e.user_id, e.face_embeddings, u.nama_lengkap
                FROM embedding e
                JOIN users u ON u.id = e.user_id WHERE u.deleted_at IS NULL
            """)
            rows = cur.fetchall()
    finally:
        conn.close()

    result = {}
    for row in rows:
        uid = row["user_id"]
        nama = row["nama_lengkap"]
        try:
            emb = np.array(json.loads(row["face_embeddings"]), dtype=np.float32)
            if emb.shape[0] != 512:
                continue
            if uid not in result:
                result[uid] = {"embeddings": [], "nama_lengkap": nama, "mean_embedding": None}
            result[uid]["embeddings"].append(emb)
        except Exception:
            continue
 
    for uid, data in result.items():
        if data["embeddings"]:
            mean = np.mean(data["embeddings"], axis=0)
            norm = np.linalg.norm(mean)
            data["mean_embedding"] = (mean/norm) if norm > 0 else mean

    _embedding_cache["data"] = result
    _embedding_cache["ts"] = now
    return result


def invalidate_embedding_cache():
    
    _embedding_cache["data"] = None
    _embedding_cache["ts"] = 0

def extract_embedding(frame_bgr: np.ndarray):
    if frame_bgr is None or frame_bgr.size == 0:
        return None, "Frame kosong"

    app = init_face_app()
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    faces = app.get(img_rgb)

    if not faces:
        return None, "Wajah tidak terdeteksi"

    if len(faces) > 1:
        areas = [(f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]) for f in faces]
        face = faces[int(np.argmax(areas))]
    else:
        face = faces[0]

    emb = face.normed_embedding.astype(np.float32)
    norm = np.linalg.norm(emb)
    if norm == 0:
        return None, 'Embedding Kosong'
    emb_normalized = emb /norm

    return emb_normalized, None

def nama_to_key(nama_lengkap: str) -> str:
    return nama_lengkap.lower().replace(" ", "_")

def recognize(embedding: np.ndarray, threshold: float = 0.55) -> dict:
    db_data = load_embeddings_from_db()

    if not db_data:
        return {"recognized": False, "user_key": None, "user_id": None, "similarity": 0.0, "threshold": threshold}

    best_user_id  = None
    best_user_key = None
    best_sim      = -1.0

    for uid, data in db_data.items():
        mean_emb = data.get("mean_embedding")
        if mean_emb is None:
            continue
        sim = float(cosine_similarity([embedding], [mean_emb])[0][0])
        if sim > best_sim:
            best_sim      = sim
            best_user_id  = uid
            best_user_key = nama_to_key(data["nama_lengkap"])

    recognized = best_sim >= threshold

    return {
        "recognized": recognized,
        "user_key":   best_user_key if recognized else None,
        "user_id":    best_user_id  if recognized else None,
        "similarity": round(best_sim, 4),
        "threshold":  threshold,
    }

def _enhance(frame_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge((l, a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def quick_identify(frame_bgr: np.ndarray, threshold: float = 0.55) -> dict: 
    embedding, err = extract_embedding(frame_bgr)
    if embedding is None:
        return {"name": "Tidak Dikenali", "similarity": 0.0}
    db_data = load_embeddings_from_db()
    if not db_data:
        return {"name": "Tidak Dikenali", "similarity": 0.0}
    best_sim  = -1.0
    best_name = "Tidak Dikenali"

    for uid, data in db_data.items():
        mean_emb = data.get("mean_embedding")
        if mean_emb is None:
            continue
        sim = float(cosine_similarity([embedding], [mean_emb])[0][0])
        if sim > best_sim:
            best_sim  = sim
            best_name = data["nama_lengkap"]
    if best_sim < threshold:
        best_name = "Tidak Dikenali"

    return {"name": best_name, "similarity": round(best_sim, 4)}


def load_embedding_for_user(user_id: int): 
    db_data = load_embeddings_from_db()
    data = db_data.get(user_id)
    if not data or data.get("mean_embedding") is None:
        return None, None
    return data["mean_embedding"], data["nama_lengkap"]


def quick_identify_user(frame_bgr: np.ndarray, user_id: int, threshold: float = 0.55) -> dict:
    embedding, err = extract_embedding(frame_bgr) 
    if embedding is None:
        return {"name": "Tidak Dikenali", "similarity": 0.0}

    mean_emb, nama = load_embedding_for_user(user_id)
    if mean_emb is None:
        return {"name": "Tidak Dikenali", "similarity": 0.0}

    sim = float(cosine_similarity([embedding], [mean_emb])[0][0])
    if sim < threshold:
        return {"name": "Tidak Dikenali", "similarity": round(sim, 4)}

    return {"name": nama, "similarity": round(sim, 4)}