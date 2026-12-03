"""
Face landmarks for the mouth-movement check, working across MediaPipe versions.

MediaPipe 0.10.30+ removed the legacy `mp.solutions` API (FaceMesh). Newer versions
only ship the Tasks API (FaceLandmarker), which needs a `.task` model file. This
module uses FaceMesh when it exists and FaceLandmarker otherwise, downloading the
model once to ~/.cache/clipsai (or $CLIPSAI_FACE_LANDMARKER_MODEL if set).
Both return the same 468-point mesh indices, so callers don't change.
"""
# standard library imports
import logging
import os
import urllib.request

# 3rd party imports
import mediapipe as mp
import numpy as np

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


def _model_path() -> str:
    path = os.environ.get("CLIPSAI_FACE_LANDMARKER_MODEL")
    if path:
        return path
    cache = os.path.join(os.path.expanduser("~"), ".cache", "clipsai")
    path = os.path.join(cache, "face_landmarker.task")
    if not os.path.exists(path):
        os.makedirs(cache, exist_ok=True)
        logging.info("Downloading MediaPipe face landmarker model to %s", path)
        tmp = path + ".part"
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, tmp)
        os.replace(tmp, path)
    return path


class FaceMesher:
    """Returns face landmarks in pixel coordinates, or None if no face is found."""

    def __init__(self) -> None:
        solutions = getattr(mp, "solutions", None)
        if solutions is not None and hasattr(solutions, "face_mesh"):
            self._legacy = solutions.face_mesh.FaceMesh()
            self._landmarker = None
        else:
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=_model_path()),
                running_mode=vision.RunningMode.IMAGE,
                num_faces=1,
            )
            self._legacy = None
            self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def landmarks(self, face: np.ndarray):
        """
        face: RGB image (H, W, 3). Returns an (N, 2) array of pixel coordinates.
        """
        if face.size == 0:
            return None
        if self._legacy is not None:
            results = self._legacy.process(face)
            if results.multi_face_landmarks is None:
                return None
            points = results.multi_face_landmarks[0].landmark
        else:
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(face, dtype=np.uint8),
            )
            results = self._landmarker.detect(image)
            if not results.face_landmarks:
                return None
            points = results.face_landmarks[0]
        out = np.array([[p.x, p.y] for p in points], dtype=float)
        out[:, 0] *= face.shape[1]
        out[:, 1] *= face.shape[0]
        return out

    def close(self) -> None:
        for obj in (self._legacy, self._landmarker):
            if obj is not None and hasattr(obj, "close"):
                obj.close()
