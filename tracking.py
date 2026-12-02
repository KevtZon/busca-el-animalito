"""
tracking.py — Seguimiento y suavizado de la posición de cada mano.

Estructura central: collections.deque(maxlen=N).
* Guarda solo las N posiciones más recientes: al llegar una nueva, la más
  vieja sale sola en O(1). Una lista haría `pop(0)` en O(n).
* Cada entrada lleva su marca de tiempo; las que superan SMOOTHING_MAX_AGE_S
  se ignoran, así nunca se usa información demasiado antigua.
"""

from __future__ import annotations

from collections import deque
from typing import Callable

import config
from vision import HandObservation

Mapper = Callable[[float, float], tuple[float, float]]


class SmoothedPoint:
    """Promedio móvil ponderado sobre un deque de posiciones recientes."""

    def __init__(self, window: int = config.SMOOTHING_WINDOW,
                 max_age_s: float = config.SMOOTHING_MAX_AGE_S) -> None:
        self.history: deque[tuple[float, float, float]] = deque(maxlen=window)
        self.max_age_s = max_age_s

    def add(self, t: float, x: float, y: float) -> None:
        self.history.append((t, x, y))

    def clear(self) -> None:
        self.history.clear()

    def value(self, now: float) -> tuple[float, float] | None:
        """Posición suavizada. Pesos 1, 2, 3…: lo reciente pesa más, así el
        cursor no se siente «atrasado» pero sí deja de vibrar."""
        recent = [(x, y) for (t, x, y) in self.history if now - t <= self.max_age_s]
        if not recent:
            return None
        total = sx = sy = 0.0
        for weight, (x, y) in enumerate(recent, start=1):
            sx += weight * x
            sy += weight * y
            total += weight
        return sx / total, sy / total

    def __len__(self) -> int:
        return len(self.history)


class HandTracker:
    """Mantiene un cursor suavizado por cada mano (máximo dos).

    Las manos se identifican por su lateralidad ("Left"/"Right"). Si MediaPipe
    etiqueta dos manos igual (pasa a veces), se distinguen por su posición X.
    """

    def __init__(self) -> None:
        self.tracks: dict[str, SmoothedPoint] = {}
        self.last_seen: dict[str, float] = {}
        self.last_any_hand: float | None = None
        self.valid_detections = 0

    def reset(self) -> None:
        self.tracks.clear()
        self.last_seen.clear()
        self.last_any_hand = None

    @staticmethod
    def _keys(observations: list[HandObservation]) -> list[str]:
        labels = [o.handedness for o in observations]
        if len(set(labels)) == len(labels):
            return labels
        order = sorted(range(len(observations)), key=lambda i: observations[i].palm[0])
        keys = [""] * len(observations)
        for rank, i in enumerate(order):
            keys[i] = ("Left", "Right")[min(rank, 1)]
        return keys

    def update(self, now: float, observations: list[HandObservation],
               mapper: Mapper) -> dict[str, tuple[float, float]]:
        """Agrega las detecciones nuevas y devuelve los cursores vigentes."""
        for key, obs in zip(self._keys(observations), observations):
            gx, gy = mapper(*obs.palm)
            self.tracks.setdefault(key, SmoothedPoint()).add(now, gx, gy)
            self.last_seen[key] = now
            self.valid_detections += 1
        if observations:
            self.last_any_hand = now

        cursors: dict[str, tuple[float, float]] = {}
        for key in list(self.tracks):
            # Pérdida breve (≤ LOST_GRACE_S): se mantiene la última posición.
            # Pérdida larga: se borra el historial para no usar datos viejos.
            if now - self.last_seen.get(key, -1e9) > config.LOST_GRACE_S:
                del self.tracks[key]
                self.last_seen.pop(key, None)
                continue
            pos = self.tracks[key].value(now)
            if pos is not None:
                cursors[key] = pos
        return cursors

    def seconds_without_hands(self, now: float) -> float:
        if self.last_any_hand is None:
            return float("inf")
        return now - self.last_any_hand
