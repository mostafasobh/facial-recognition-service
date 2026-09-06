from deepface import DeepFace
import tempfile
import os

MODEL_NAME = "ArcFace"


class NoFaceDetected(Exception):
    """The image contains nothing the detector recognises as a face."""


class MultipleFacesDetected(Exception):
    """More than one face, and the caller did not say which one it wants.

    Carries the detected boxes so the caller can ask the user to pick one.
    """

    def __init__(self, faces):
        self.faces = faces
        super().__init__("Multiple faces detected (%d)." % len(faces))


def _represent(image_bytes: bytes, align: bool = True) -> list:
    """Every face in the image, with its embedding and box."""
    # Write image to temp file (DeepFace expects a path)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    try:
        # retinaface > mtcnn > opencv for accuracy. enforce_detection stays on:
        # an embedding of something that is not a face would silently poison
        # the search.
        return DeepFace.represent(
            img_path=tmp_path,
            model_name=MODEL_NAME,
            enforce_detection=True,
            detector_backend="retinaface",
            align=align,
            normalization="ArcFace",
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _box(rep) -> dict:
    area = rep.get("facial_area", {}) or {}
    return {
        "x": int(area.get("x", 0)),
        "y": int(area.get("y", 0)),
        "w": int(area.get("w", 0)),
        "h": int(area.get("h", 0)),
        "confidence": float(rep.get("face_confidence", 0) or 0),
    }


def _closest(reps, chosen: dict):
    """The detected face whose centre is nearest the one the caller picked.

    The caller sends back a box from a previous detection rather than an index,
    so a change in detector ordering between the two calls cannot quietly
    return a different person - which here would mean phoning the wrong family.
    """
    target_cx = chosen["x"] + chosen["w"] / 2.0
    target_cy = chosen["y"] + chosen["h"] / 2.0

    def distance(rep):
        box = _box(rep)
        cx = box["x"] + box["w"] / 2.0
        cy = box["y"] + box["h"] / 2.0
        return (cx - target_cx) ** 2 + (cy - target_cy) ** 2

    return min(reps, key=distance)


def extract_embedding(image_bytes: bytes, chosen_face: dict = None,
                      align: bool = True) -> list:
    """Face embedding for the image, as a list of floats.

    With several faces present the caller must say which one it means, by
    passing back one of the boxes from a previous MultipleFacesDetected.

    Raises:
        NoFaceDetected: nothing detectable in the image.
        MultipleFacesDetected: several faces and no choice given.
    """
    try:
        reps = _represent(image_bytes, align=align)
    except ValueError as exc:
        # DeepFace raises ValueError when enforce_detection finds nothing.
        raise NoFaceDetected(str(exc))

    if not reps:
        raise NoFaceDetected("No face detected in image.")

    if len(reps) == 1:
        return reps[0]["embedding"]

    if chosen_face is None:
        raise MultipleFacesDetected([_box(rep) for rep in reps])

    return _closest(reps, chosen_face)["embedding"]
