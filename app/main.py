from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from PIL import Image
import io

from app.face import (
    extract_embedding,
    NoFaceDetected,
    MultipleFacesDetected,
)

app = FastAPI(title="DeepFace Embedding Service")


@app.post("/embed")
async def embed_face(
    file: UploadFile = File(...),
    face_x: int = Form(None),
    face_y: int = Form(None),
    face_w: int = Form(None),
    face_h: int = Form(None),
):
    """Embedding for the one face in the image.

    When the image holds several faces the caller gets 200 with the list of
    boxes instead of an embedding, and repeats the request with the box it
    wants. Previously any of this raised and came back as a bare 500, which
    the app then showed to users as "service unavailable".
    """
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Invalid image type")

    image_bytes = await file.read()

    chosen = None
    if None not in (face_x, face_y, face_w, face_h):
        chosen = {"x": face_x, "y": face_y, "w": face_w, "h": face_h}

    try:
        embedding = extract_embedding(image_bytes, chosen_face=chosen)
    except MultipleFacesDetected as exc:
        width, height = _dimensions(image_bytes)
        return {
            "multiple_faces": True,
            "faces": exc.faces,
            "image_width": width,
            "image_height": height,
        }
    except NoFaceDetected as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {
        "model": "ArcFace",
        "embedding": embedding,
    }


def _dimensions(image_bytes: bytes):
    """Pixel size of the uploaded image, so the caller can place the boxes."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return img.width, img.height
    except Exception:
        return None, None


@app.get("/health")
def health():
    return {"status": "ok"}
