import base64
import cv2
import numpy as np
from fastapi import HTTPException

def decode_image(b64_str : str)-> np.ndarray:
    try:
        if ',' in b64_str:
            _, encoded = b64_str.split(',', 1)
        else:
            encode = b64_str

        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            raise ValueError("cv2.imcode return none")
        return frame
    
    except HTTPException:
        raise 
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"gambar tidak bisa didecode: {str(e)}")