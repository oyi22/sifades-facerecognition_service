from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes import health, liveness, recognition
from app.routes import enrollment

app = FastAPI(
    title="SIFADES Face Recognition Service",
    description="Liveness Detection + Face Recognition untuk Absensi Perangkat Desa",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    print("SERVER FACE RECOGNITION RUNNING")

app.include_router(health.router)
app.include_router(liveness.router)
app.include_router(recognition.router)
app.include_router(enrollment.router)