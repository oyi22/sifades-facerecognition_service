from pydantic import BaseModel
from typing import List, Optional

class LivenessCheckRequest(BaseModel):
    image_base64: str
    challenge : str

class IdentifyRequest(BaseModel):
    image_base64: str

class LivenessFrameRequest(BaseModel):
    user_id: int
    frame: str

class VerifyRequest(BaseModel):
    user_id: int
    frame: str
    embedding: List[float]