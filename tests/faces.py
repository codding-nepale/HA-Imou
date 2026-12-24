"""A synthetic face to photograph, and stand-ins for the two models.

The models are not published yet, and a photograph of a real person is
biometric data that has no business in a repository: so the face here is
drawn, and the detector and the embedder are told what to answer. Shared by
the gate's own tests and by the panel's, so that both are judging the same
picture.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter

from custom_components.imou_vd1_local.vision.detect import Face

# A face this wide in the frame: comfortably over the floor, so that a test
# about the light is not quietly also a test about the size.
WIDE = 240


def draw(
    width: int = 640,
    height: int = 640,
    *,
    face_width: int = WIDE,
    centre: tuple[int, int] | None = None,
    tilt: float = 0.0,
    nose_shift: float = 0.0,
) -> tuple[np.ndarray, Face]:
    """A head-and-shoulders portrait, and where its five landmarks are.

    Light grey oval on a dark ground, with the grain, the eyes, the nostrils
    and the mouth that a real face gives a sharpness measure something to
    read. ``tilt`` turns the eye line, ``nose_shift`` slides the nose toward
    one eye as a turned head does.
    """
    rng = np.random.default_rng(11)
    frame = np.full((height, width, 3), 42, dtype=np.uint8)
    cx, cy = centre or (width // 2, height // 2)
    half_w = face_width / 2
    half_h = face_width * 0.65
    rows, cols = np.mgrid[0:height, 0:width]
    oval = ((cols - cx) / half_w) ** 2 + ((rows - cy) / half_h) ** 2 <= 1.0
    skin = np.clip(168 + rng.normal(0, 9, (height, width)), 0, 255)
    for channel in range(3):
        frame[..., channel] = np.where(oval, skin, frame[..., channel])

    def disc(x: float, y: float, radius: float, value: int) -> None:
        inside = (cols - x) ** 2 + (rows - y) ** 2 <= radius**2
        for channel in range(3):
            frame[..., channel] = np.where(inside, value, frame[..., channel])

    # The eye line, turned by `tilt` degrees about the centre of the face.
    gap = face_width * 0.31
    angle = np.deg2rad(tilt)
    offset = np.array([np.cos(angle), np.sin(angle)]) * (gap / 2)
    eye_mid = np.array([cx, cy - face_width * 0.10])
    right_eye = eye_mid - offset  # the person's own right: nearer x = 0
    left_eye = eye_mid + offset
    for eye in (right_eye, left_eye):
        disc(eye[0], eye[1], face_width * 0.085, 54)  # the eye's dark part
        disc(eye[0], eye[1], face_width * 0.030, 232)  # and its highlight
        disc(eye[0], eye[1] - face_width * 0.11, face_width * 0.05, 96)  # brow

    mouth_mid = eye_mid + np.array([0.0, face_width * 0.42])
    nose = eye_mid + np.array([nose_shift * gap, face_width * 0.20])
    disc(nose[0] - face_width * 0.05, nose[1], face_width * 0.028, 108)
    disc(nose[0] + face_width * 0.05, nose[1], face_width * 0.028, 108)
    disc(mouth_mid[0], mouth_mid[1], face_width * 0.115, 118)
    disc(mouth_mid[0], mouth_mid[1] - face_width * 0.02, face_width * 0.085, 206)
    right_mouth = mouth_mid - np.array([gap * 0.42, 0.0])
    left_mouth = mouth_mid + np.array([gap * 0.42, 0.0])

    box = (
        int(cx - half_w),
        int(cy - half_h),
        int(face_width),
        int(half_h * 2),
    )
    landmarks = np.array(
        [right_eye, left_eye, nose, right_mouth, left_mouth], dtype=np.float32
    )
    return frame, Face(box=box, score=0.95, landmarks=landmarks)


def blur(frame: np.ndarray, radius: float) -> np.ndarray:
    image = Image.fromarray(frame[..., ::-1]).filter(
        ImageFilter.GaussianBlur(radius)
    )
    return np.asarray(image)[..., ::-1].copy()


def cover(frame: np.ndarray, face: Face, where: str) -> np.ndarray:
    """Lay something opaque over the eyes or over the mouth."""
    frame = frame.copy()
    rows, cols = np.mgrid[0 : frame.shape[0], 0 : frame.shape[1]]
    gap = float(np.linalg.norm(face.landmarks[1] - face.landmarks[0]))
    if where == "eyes":
        mid = (face.landmarks[0] + face.landmarks[1]) / 2
        half_w, half_h, value = gap * 0.85, gap * 0.30, 22
    else:
        mid = (face.landmarks[3] + face.landmarks[4]) / 2
        half_w, half_h, value = gap * 0.80, gap * 0.55, 196
    patch = (np.abs(cols - mid[0]) <= half_w) & (np.abs(rows - mid[1]) <= half_h)
    for channel in range(3):
        frame[..., channel] = np.where(patch, value, frame[..., channel])
    return frame


def jpeg(frame: np.ndarray, quality: int = 95) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(frame[..., ::-1]).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


class FakeDetector:
    """A stand-in for YuNet that finds what the test says it finds."""

    def __init__(self, *faces: Face, blow_up: bool = False) -> None:
        self._faces = faces
        self._blow_up = blow_up

    def faces(self, frame: np.ndarray) -> list[Face]:
        if self._blow_up:
            raise ValueError("is this YuNet, at this input size?")
        return list(self._faces)


class FakeEmbedder:
    """A stand-in for SFace, answering with the vector the test chose."""

    def __init__(self, vector: np.ndarray | None = None, *, blow_up=False) -> None:
        if vector is None:
            vector = np.zeros(128, dtype=np.float32)
            vector[0] = 1.0
        self.given = vector
        self._blow_up = blow_up

    def vector(self, frame: np.ndarray, face: Face) -> np.ndarray:
        if self._blow_up:
            raise ValueError("the model did not answer with one vector")
        return self.given


def unit(*parts: float) -> np.ndarray:
    """A vector of length 1, pointing where the test says."""
    vector = np.zeros(128, dtype=np.float32)
    for index, value in enumerate(parts):
        vector[index] = value
    return vector / np.linalg.norm(vector)
