from deepface import DeepFace
from PIL import Image
import tempfile
import os
import io

MODEL_NAME = "ArcFace"

def extract_embedding(image_bytes: bytes, align: bool = True) -> list:
    """
    Receives raw image bytes
    Returns face embedding as a Python list
    
    Args:
        image_bytes: Raw image bytes
        align: Whether to align face before embedding (recommended: True)
    
    Returns:
        Face embedding as a list of floats
        
    Raises:
        ValueError: If no face is detected or multiple faces found
    """
    
    # Write image to temp file (DeepFace expects a path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    try:
        # CRITICAL: Use better detector backend for accuracy
        # retinaface > mtcnn > opencv for accuracy
        # opencv is fastest but least accurate
        rep = DeepFace.represent(
            img_path=tmp_path,
            model_name=MODEL_NAME,
            enforce_detection=True,  # IMPORTANT: Should be True for production
            detector_backend="retinaface",  # Much better than opencv
            align=align,  # Face alignment improves accuracy significantly
            normalization="ArcFace"  # Use model-specific normalization
        )

        # Check if multiple faces detected
        if len(rep) > 1:
            raise ValueError(f"Multiple faces detected ({len(rep)}). Please provide image with single face.")
        
        if len(rep) == 0:
            raise ValueError("No face detected in image.")

        embedding = rep[0]["embedding"]

        # DeepFace ArcFace already returns L2-normalized embeddings
        # Return as-is to avoid double normalization (Rails will normalize once)
        return embedding

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def extract_embedding_robust(image_bytes: bytes) -> dict:
    """
    Robust version that tries multiple detector backends
    Returns embedding along with detection confidence
    """
    
    # Try detectors in order of accuracy
    detectors = ["retinaface", "mtcnn", "ssd", "opencv"]
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    try:
        last_error = None
        
        for detector in detectors:
            try:
                rep = DeepFace.represent(
                    img_path=tmp_path,
                    model_name=MODEL_NAME,
                    enforce_detection=True,
                    detector_backend=detector,
                    align=True,
                    normalization="ArcFace"
                )
                
                if len(rep) == 1:
                    embedding = rep[0]["embedding"]
                    face_region = rep[0].get("facial_area", {})

                    # DeepFace ArcFace already returns L2-normalized embeddings
                    # Return as-is to avoid double normalization (Rails will normalize once)

                    return {
                        "embedding": embedding,
                        "detector_used": detector,
                        "face_region": face_region,
                        "confidence": face_region.get("confidence", None)
                    }
                elif len(rep) > 1:
                    raise ValueError(f"Multiple faces detected: {len(rep)}")
                    
            except Exception as e:
                last_error = e
                continue
        
        # If all detectors failed
        raise ValueError(f"Could not detect face with any detector. Last error: {last_error}")
        
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)