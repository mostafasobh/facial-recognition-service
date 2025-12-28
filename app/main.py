from fastapi import FastAPI, UploadFile, File, HTTPException
from app.face import extract_embedding

app = FastAPI(title="DeepFace Embedding Service")

@app.post("/embed")
async def embed_face(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid image type")

    image_bytes = await file.read()

    try:
        embedding = extract_embedding(image_bytes)
        return {
            "model": "ArcFace",
            "embedding": embedding
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}
