# import os
# from fastapi import APIRouter

# router = APIRouter()

# PKL_PATH = os.path.join(
#     os.path.dirname(__file__), '..', '..', 'embeddings', 'face_embeddings.pkl'
# )

# @router.get("/healt")
# async def healt():
#     return {
#         "status" : "okk",
#         "embeedings_loaded" : os.path.exists(PKL_PATH)
#     }