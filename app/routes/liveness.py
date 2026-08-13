from fastapi import APIRouter
from app.schemas.request import LivenessCheckRequest, LivenessFrameRequest
from app.helpers.image import decode_image
from utils.yolo_detector import detect_face
from utils.liveness import analyze_liveness, reset_session
from utils.recognition import quick_identify_user 
 
router = APIRouter()

CHALLENGE_LABELS = {
    "blink": "Kedipkan mata",
    "head_left":  "Tengok ke kiri",
    "head_right": "Tengok ke kanan",
}

@router.post("/api/liveness/check")
async def liveness_check(req: LivenessCheckRequest):
    if req.challenge not in CHALLENGE_LABELS:
        return {
            "success": False, "face_detected": False, "passed": False,
            "message": "Challenge tidak valid.", "bbox": None,
            "recognized_name": None, "recognized_score": 0.0,
        }

    try:
        frame  = decode_image(req.image_base64)
        face   = detect_face(frame)
        result = analyze_liveness(frame, req.challenge, req.user_id)

        if not face["detected"]:
            return {
                "success": True, "face_detected": False, "passed": False,
                "message": "Arahkan wajah ke kamera", "bbox": None,
                "recognized_name": None, "recognized_score": 0.0,
            }

        return {
            "success":          True,
            "face_detected":    True,
            "passed":           bool(result["challenge_met"]),
            "message":          "Challenge terpenuhi!" if result["challenge_met"] else CHALLENGE_LABELS[req.challenge],
            "bbox":             face["bbox"],
            "recognized_name":  None,
            "recognized_score": 0.0,
        }

    except Exception as e:
        print(f"[ERROR liveness] {e}")
        return {
            "success": False, "face_detected": False, "passed": False,
            "message": str(e), "bbox": None,
            "recognized_name": None, "recognized_score": 0.0,
        }


@router.post("/recognition/liveness/frame")
async def liveness_frame(req: LivenessFrameRequest):
    try:
        frame = decode_image(req.frame)
        face  = detect_face(frame)
        return {
            "success":  True,
            "user_id":  req.user_id,
            "face_detected": face["detected"],
            "bbox": face["bbox"],
            "confidence":   round(face["confidence"], 4),
            "message":  "Wajah terdeteksi" if face["detected"] else "Wajah tidak terdeteksi"
        }
    except Exception as e:
        return {
            "success": False, "user_id": req.user_id, "face_detected": False,
            "bbox": None, "confidence": 0.0, "message": str(e)
        }


@router.post("/api/liveness/finalize")
async def liveness_finalize(req: LivenessCheckRequest):
    try:
        frame     = decode_image(req.image_base64)
        print("FINALIZE USER:", req.user_id)
        id_result = quick_identify_user(frame, req.user_id)
        print("IDENTIFY RESULT:", id_result)
        return {
            "success":          True,
            "recognized_name":  id_result["name"],
            "recognized_score": id_result["similarity"],
        }
    except Exception as e:
        print(f"[ERROR liveness_finalize] {e}")
        return {
            "success": False, "recognized_name": None, "recognized_score": 0.0, "message": str(e)
        }
    
@router.post("/api/liveness/reset")
async def liveness_reset(req: dict):
    from utils.liveness import reset_session
    reset_session(req.get("user_id"))
    return {"success": True}