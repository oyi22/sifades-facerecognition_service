import os
import tempfile
from pathlib import Path

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    HTTPException,
)

from utils.enrollment import (
    extract_embeddings_from_video,
    save_embeddings_to_db,
)
from utils.recognition import invalidate_embedding_cache

router = APIRouter(
    prefix="/api/enrollment",
    tags=["enrollment"]
)

@router.post("/process")
async def process_enrollment(
    video: UploadFile = File(...),
    user_id: int = Form(...),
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

    suffix = (
        Path(video.filename or "enrollment.webm").suffix
        or ".webm"
    )

    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as tmp:
            tmp.write(await video.read())
            tmp_path = tmp.name

        embeddings = extract_embeddings_from_video(
            tmp_path,
            target_frames=20
        )

        if len(embeddings) < 5:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Hanya berhasil ekstrak "
                    f"{len(embeddings)} embedding, "
                    "minimal butuh 5. "
                    "Pastikan wajah terlihat jelas "
                    "dan pencahayaan cukup."
                )
            )

        saved = save_embeddings_to_db(user_id, embeddings)
        invalidate_embedding_cache()

        return {
            "success": True,
            "embeddings_saved": saved,
            "message": (
                f"Berhasil generate dan simpan "
                f"{saved} embeddings "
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