"""
calibration.py — Calibración inicial y normalización de coordenadas.

Durante ≈1 segundo el jugador mantiene la mano abierta dentro del recuadro.
Con esas muestras (guardadas en un deque) se obtiene:
  * posición neutra (dónde descansa la mano de ESTA persona),
  * escala relativa de la mano (qué tan cerca está de la cámara),
  * estabilidad del seguimiento (temblor medio en «tamaños de mano»),
  * ganancia de movimiento adaptada a la distancia.
Con ese perfil, `CalibrationProfile.to_game()` convierte la palma detectada en
coordenadas de juego: la posición neutra queda en el centro de la pantalla.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

import config
from vision import HandObservation


@dataclass(frozen=True)
class CalibrationProfile:
    neutral_x: float
    neutral_y: float
    hand_scale: float
    jitter: float
    gain: float

    def to_game(self, x: float, y: float) -> tuple[float, float]:
        """Normaliza una posición de cámara a coordenadas de juego [0, 1]."""
        lo, hi = config.PLAY_MARGIN, 1.0 - config.PLAY_MARGIN
        gx = 0.5 + (x - self.neutral_x) * self.gain
        gy = 0.5 + (y - self.neutral_y) * self.gain
        return float(np.clip(gx, lo, hi)), float(np.clip(gy, lo, hi))

    @classmethod
    def identity(cls) -> "CalibrationProfile":
        """Perfil neutro (sin calibrar): la cámara se usa tal cual."""
        return cls(0.5, 0.5, config.REFERENCE_HAND_SCALE, 0.0, 1.0)


@dataclass(frozen=True)
class CalibrationStatus:
    progress: float          # 0..1
    message: str             # instrucción para el jugador
    code: str                # sin_mano | fuera | lejos | cerca | zona | quieta | midiendo | lista
    hand_in_zone: bool
    profile: CalibrationProfile | None = None

    @property
    def done(self) -> bool:
        return self.profile is not None


def compute_gain(hand_scale: float) -> float:
    """Mano pequeña (lejos) → más ganancia; mano grande (cerca) → menos."""
    raw = config.BASE_GAIN * config.REFERENCE_HAND_SCALE / max(hand_scale, 1e-6)
    lo, hi = config.GAIN_LIMITS
    return float(np.clip(raw, lo, hi))


class Calibrator:
    """Máquina de estados de la calibración. Es repetible: `reset()`."""

    def __init__(self, required_frames: int = config.CALIB_REQUIRED_FRAMES) -> None:
        self.required = required_frames
        self.samples: deque[tuple[float, float, float]] = deque(maxlen=required_frames)

    def reset(self) -> None:
        self.samples.clear()

    def _status(self, code: str, msg: str, in_zone: bool = False) -> CalibrationStatus:
        return CalibrationStatus(len(self.samples) / self.required, msg, code, in_zone)

    def update(self, observations: list[HandObservation]) -> CalibrationStatus:
        if not observations:
            self.reset()
            return self._status("sin_mano", "No veo tu mano. Muéstrala abierta frente a la cámara.")

        # Si hay dos manos, se calibra con la más cercana (la más grande).
        hand = max(observations, key=lambda o: o.scale)
        x, y = hand.palm
        scale = hand.scale
        x1, y1, x2, y2 = config.CALIB_ZONE
        in_zone = x1 <= x <= x2 and y1 <= y <= y2

        if scale < config.CALIB_MIN_HAND_SCALE:
            self.reset()
            return self._status("lejos", "Estás muy lejos. Acércate un poco a la cámara.", in_zone)
        if scale > config.CALIB_MAX_HAND_SCALE:
            self.reset()
            return self._status("cerca", "Estás muy cerca. Aleja un poco la mano.", in_zone)
        if not hand.fully_visible():
            self.reset()
            return self._status("fuera", "Tu mano se sale de la imagen. Llévala más al centro.", in_zone)
        if not in_zone:
            self.reset()
            return self._status("zona", "Coloca la palma dentro del recuadro verde.", in_zone)

        self.samples.append((x, y, scale))
        arr = np.array(self.samples)
        mean_scale = float(arr[:, 2].mean())
        centroid = arr[:, :2].mean(axis=0)
        jitter = float(np.mean(np.hypot((arr[:, 0] - centroid[0]) * hand.aspect,
                                        arr[:, 1] - centroid[1])) / mean_scale)

        if len(self.samples) >= 3 and jitter > config.CALIB_MAX_JITTER:
            # Demasiado movimiento: se conservan solo las 2 últimas muestras.
            keep = list(self.samples)[-2:]
            self.samples.clear()
            self.samples.extend(keep)
            return self._status("quieta", "Mantén la mano quieta un momento…", True)

        if len(self.samples) < self.required:
            return self._status("midiendo", "¡Muy bien! Quédate así…", True)

        profile = CalibrationProfile(
            neutral_x=float(centroid[0]),
            neutral_y=float(centroid[1]),
            hand_scale=mean_scale,
            jitter=jitter,
            gain=compute_gain(mean_scale),
        )
        return CalibrationStatus(1.0, "¡Calibración lista! Prepárate…", "lista", True, profile)
