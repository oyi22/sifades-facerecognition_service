from fastapi import APIRouter
from app.schemas.request import LivenessCheckRequest, LivenessFrameRequest
from app.helpers.image import decode_image
from utils.yolo_detector import detect_face
from utils.liveness import analyze_liveness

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
            "success": False,
            "face_detected": False,
            "passed": False,
            "message": "Challenge tidak valid. Gunakan: blink | head_left | head_right",
            "bbox": None
        }

    try:
        frame = decode_image(req.image_base64)

        yolo = detect_face(frame)

        if not yolo["detected"]:
            return {
                "success": True,
                "face_detected": False,
                "passed": False,
                "message": "Arahkan wajah ke kamera",
                "bbox": None
            }

 
        crop = yolo["cropped"]
        if crop is None or crop.size == 0:
            crop = frame  
        result = analyze_liveness(crop, req.challenge)

        return {
            "success": True,
            "face_detected": result["face_detected"],
            "passed": result["challenge_met"],
            "message": "Challenge terpenuhi!" if result["challenge_met"] else CHALLENGE_LABELS[req.challenge],
            "bbox": yolo["bbox"]   
        }

    except Exception as e:
        return {
            "success": False,
            "face_detected": False,
            "passed": False,
            "message": str(e),
            "bbox": None
        }
 

@router.post("/recognition/liveness/frame")
async def liveness_frame(req: LivenessFrameRequest): 
    try:
        frame = decode_image(req.frame)
        yolo  = detect_face(frame)

        return {
            "success": True,
            "user_id": req.user_id,
            "face_detected": yolo["detected"],
            "bbox": yolo["bbox"],
            "confidence": round(yolo["confidence"], 4),
            "message": "Wajah terdeteksi" if yolo["detected"] else "Wajah tidak terdeteksi"
        }

    except Exception as e:
        return {
            "success": False,
            "user_id":  req.user_id,
            "face_detected": False,
            "bbox": None,
            "confidence": 0.0,
            "message": str(e)
        }