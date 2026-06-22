import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import cv2
import os
import pymysql
import json
from insightface.app import FaceAnalysis

_face_app = None
_model_data = {}   

def init_face_app():
    global _face_app
    if _face_app is None:
        _face_app = FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider']
        )
        _face_app.prepare(ctx_id=-1, det_size=(640, 640))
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


def load_embeddings_from_db() -> dict:
    """
    Return: { user_id: { 'embeddings': [np.ndarray], 'nama_lengkap': str } }
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur: 
            cur.execute("""
                SELECT e.user_id, e.face_embeddings, u.nama_lengkap
                FROM embedding e
                JOIN users u ON u.id = e.user_id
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
                result[uid] = {"embeddings": [], "nama_lengkap": nama}
            result[uid]["embeddings"].append(emb)
        except Exception:
            continue

    return result


def extract_embedding(frame_bgr: np.ndarray):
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
    return emb, None


def nama_to_key(nama_lengkap: str) -> str: 
    return nama_lengkap.lower().replace(" ", "_")


def recognize(embedding: np.ndarray, threshold: float = 0.60) -> dict:
    db_data = load_embeddings_from_db()

    if not db_data:
        return {
            "recognized": False,
            "user_key":   None,
            "user_id":    None,
            "similarity": 0.0,
            "threshold":  threshold,
        }

    best_user_id  = None
    best_user_key = None
    best_sim      = -1.0

    for uid, data in db_data.items():
        emb_list = data["embeddings"]
        nama     = data["nama_lengkap"]
        mean_emb = np.mean(emb_list, axis=0)
        sim = float(cosine_similarity([embedding], [mean_emb])[0][0])

        if sim > best_sim:
            best_sim      = sim
            best_user_id  = uid
            best_user_key = nama_to_key(nama)

    recognized = best_sim >= threshold

    return {
        "recognized": recognized,
        "user_key":   best_user_key if recognized else None,
        "user_id":    best_user_id  if recognized else None,
        "similarity": round(best_sim, 4),
        "threshold":  threshold,
    }