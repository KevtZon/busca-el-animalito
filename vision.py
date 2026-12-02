"""
vision.py — Detección de manos con MediaPipe (API «Tasks», HandLandmarker).

MediaPipe 1.x ya no incluye la antigua API `mp.solutions.hands`; la forma
oficial y vigente es `mediapipe.tasks.python.vision.HandLandmarker`, que usa el
mismo modelo de 21 puntos de referencia (landmarks) por mano.

Este módulo solo sabe «ver manos». No sabe nada del juego: devuelve objetos
`HandObservation`. Por eso se puede sustituir el detector (otro modelo, otra
librería) sin tocar el resto del proyecto: basta con implementar
`HandDetectorBase.detect()`.
"""

from __future__ import annotations

import atexit
import threading
import time
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import config


@dataclass(frozen=True)
class HandObservation:
    """Una mano detectada en un fotograma.

    landmarks: arreglo (21, 3) con X, Y normalizadas en [0, 1] y Z relativa
               (profundidad respecto a la muñeca; negativa = más cerca).
    handedness: "Left" o "Right" según MediaPipe.
    score: confianza de la clasificación de lateralidad.
    aspect: ancho/alto del fotograma, para medir distancias sin deformar.
    """

    landmarks: np.ndarray
    handedness: str
    score: float
    aspect: float

    def point(self, index: int) -> tuple[float, float, float]:
        x, y, z = self.landmarks[index]
        return float(x), float(y), float(z)

    def distance(self, i: int, j: int) -> float:
        """Distancia entre dos landmarks en unidades de alto (no píxeles)."""
        dx = (self.landmarks[i, 0] - self.landmarks[j, 0]) * self.aspect
        dy = self.landmarks[i, 1] - self.landmarks[j, 1]
        return float(np.hypot(dx, dy))

    @property
    def palm(self) -> tuple[float, float]:
        """Centro de la palma: promedio de muñeca y bases de los dedos."""
        pts = self.landmarks[list(config.PALM_LANDMARKS), :2]
        cx, cy = pts.mean(axis=0)
        return float(cx), float(cy)

    @property
    def scale(self) -> float:
        """Tamaño relativo de la mano (muñeca → base del dedo medio)."""
        return self.distance(config.WRIST, config.MIDDLE_MCP)

    def fully_visible(self, margin: float = config.CALIB_FRAME_MARGIN) -> bool:
        """True si los 21 puntos quedan dentro de la imagen."""
        xy = self.landmarks[:, :2]
        return bool(np.all(xy >= margin) and np.all(xy <= 1.0 - margin))


class HandDetectorBase:
    """Interfaz mínima de cualquier detector de manos del proyecto."""

    def detect(self, frame_rgb: np.ndarray) -> list[HandObservation]:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:  # pragma: no cover
        pass


def ensure_model(path: Path = config.MODEL_PATH, url: str = config.MODEL_URL) -> Path:
    """Descarga el modelo oficial si no existe y verifica que sea válido.

    Un archivo .task es un ZIP con dos redes: el detector de palmas y el
    detector de landmarks. Si el archivo está corrupto se vuelve a descargar.
    """
    path = Path(path)
    if path.exists() and zipfile.is_zipfile(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    urllib.request.urlretrieve(url, tmp)
    if not zipfile.is_zipfile(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            "El archivo descargado no es un modelo .task válido. "
            "Revisa la conexión a internet de Colab y vuelve a ejecutar la celda."
        )
    tmp.replace(path)
    return path


class MediaPipeHandDetector(HandDetectorBase):
    """Envoltura de HandLandmarker.

    * Modo VIDEO (el del juego): cada jugador tiene SU instancia, creada una
      sola vez por sesión. MediaPipe sigue la mano entre fotogramas y evita
      repetir la detección de palmas, por eso es más rápido. Exige marcas de
      tiempo crecientes, que se garantizan en `detect()`.
    * Modo IMAGE: cada fotograma es independiente; se usa en la instancia
      compartida (pruebas y celda de cámara del cuaderno).

    Un candado (Lock) evita que dos hilos usen la misma instancia a la vez.
    """

    def __init__(
        self,
        model_path: Path | str = config.MODEL_PATH,
        max_hands: int = config.MAX_HANDS,
        min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        min_presence_confidence: float = config.MIN_PRESENCE_CONFIDENCE,
        running_mode: str = "IMAGE",
    ) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.video = running_mode.upper() == "VIDEO"
        self._last_ts = -1
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO if self.video else vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_presence_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._lock = threading.Lock()

    @staticmethod
    def _resize(frame_rgb: np.ndarray, width: int = config.PROCESS_WIDTH) -> np.ndarray:
        h, w = frame_rgb.shape[:2]
        if w <= width:
            return frame_rgb
        new_h = int(round(h * width / w))
        return cv2.resize(frame_rgb, (width, new_h), interpolation=cv2.INTER_AREA)

    def detect(self, frame_rgb: np.ndarray, timestamp_s: float | None = None) -> list[HandObservation]:
        if frame_rgb is None or frame_rgb.ndim != 3:
            return []
        small = np.ascontiguousarray(self._resize(frame_rgb[..., :3]), dtype=np.uint8)
        aspect = small.shape[1] / small.shape[0]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=small)
        with self._lock:
            if self.video:
                t = time.monotonic() if timestamp_s is None else timestamp_s
                ts = max(int(t * 1000), self._last_ts + 1)   # estrictamente creciente
                self._last_ts = ts
                result = self._landmarker.detect_for_video(image, ts)
            else:
                result = self._landmarker.detect(image)
        hands: list[HandObservation] = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            cat = handed[0]
            hands.append(HandObservation(arr, cat.category_name, float(cat.score), aspect))
        return hands

    def close(self) -> None:
        with self._lock:
            try:
                self._landmarker.close()
            except RuntimeError:
                # Al apagar el intérprete MediaPipe ya cerró sus hilos;
                # el sistema operativo libera la memoria igualmente.
                pass


# --- Instancia compartida (se inicializa una sola vez por proceso) ----------
_shared: MediaPipeHandDetector | None = None
_shared_lock = threading.Lock()


def get_detector() -> MediaPipeHandDetector:
    """Devuelve el detector compartido, creándolo solo la primera vez."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = MediaPipeHandDetector(ensure_model())
            atexit.register(release_detector)  # cierre ordenado al salir
        return _shared


def create_session_detector() -> MediaPipeHandDetector:
    """Detector propio de un jugador (modo VIDEO). Se crea una vez por sesión."""
    return MediaPipeHandDetector(ensure_model(), running_mode=config.RUNNING_MODE)


def release_detector() -> None:
    """Libera los recursos nativos de MediaPipe (al cerrar la app)."""
    global _shared
    with _shared_lock:
        if _shared is not None:
            _shared.close()
            _shared = None
