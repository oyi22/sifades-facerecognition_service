import numpy as np
from fastapi import APIRouter
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
from app.schemas.request import IdentifyRequest, VerifyRequest
from app.helpers.image import decode_image
from utils.recognition import extract_embedding, recognize, _model_data

router = APIRouter()


@router.post("/api/recognition/identify")
async def recognition_identify(req: IdentifyRequest):
    try:
        frame = decode_image(req.image_base64)

        embedding, err = extract_embedding(frame)
        if embedding is None:
            return {
                "success":    False,
                "user_key":   None,
                "confidence": 0.0,
                "message":    err or "Wajah tidak terdeteksi"
            }

        result = recognize(embedding)

        if not result["recognized"]:
            return {
                "success":    False,
                "user_key":   None,
                "confidence": result["similarity"],
                "message":    f"Wajah tidak dikenali (similarity: {result['similarity']:.2f})"
            }

        return {
            "success":    True,
            "user_key":   result["user_key"],   
            "confidence": result["similarity"],
            "message":    "Wajah berhasil dikenali"
        }

    except Exception as e:
        return {
            "success":    False,
            "user_key":   None,
            "confidence": 0.0,
            "message":    str(e)
        }


@router.post("/recognition/verify")
async def recognition_verify(req: VerifyRequest):
    try:
        frame = decode_image(req.frame)

        live_embedding, err = extract_embedding(frame)
        if live_embedding is None:
            return {
                "match":      False,
                "similarity": 0.0,
                "threshold":  0.45,
                "user_id":    req.user_id,
                "message":    err or "Wajah tidak terdeteksi di frame"
            }

        db_embedding = np.array(req.embedding, dtype=np.float32)
        similarity   = float(cos_sim([live_embedding], [db_embedding])[0][0])

        threshold = 0.60
        if _model_data and "threshold" in _model_data:
            threshold = float(_model_data["threshold"])

        matched = similarity >= threshold

        return {
            "match":      matched,
            "similarity": round(similarity, 4),
            "threshold":  threshold,
            "user_id":    req.user_id,
            "message":    "Wajah cocok" if matched else "Wajah tidak cocok"
        }

    except Exception as e:
        return {
            "match":      False,
            "similarity": 0.0,
            "threshold":  0.60,
            "user_id":    req.user_id,
            "message":    str(e)
        }