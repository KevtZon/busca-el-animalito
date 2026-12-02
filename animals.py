"""
animals.py — Catálogo de animales, sprites y administración de objetivos.

* ANIMAL_CATALOG (dict): propiedades de cada especie (nombre, colores, forma
  de orejas, emoji para la interfaz web). Buscar una especie es O(1).
* AnimalManager.active (list): animales en pantalla en este momento. Se
  recorre completa en cada fotograma para moverlos y detectar contactos.
* SPECIES (list): especies disponibles, de donde se sortea el objetivo.

Los dibujos se generan por código (no se usan imágenes externas con
derechos de autor) y se guardan en caché: cada combinación especie+tamaño se
dibuja una sola vez.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

import config

ANIMAL_CATALOG: dict[str, dict] = {
    "gato":   {"nombre": "Gato",   "emoji": "🐱", "cara": (247, 167, 82),  "detalle": (255, 226, 190), "orejas": "triangulo"},
    "perro":  {"nombre": "Perro",  "emoji": "🐶", "cara": (196, 140, 92),  "detalle": (240, 214, 180), "orejas": "caidas"},
    "rana":   {"nombre": "Rana",   "emoji": "🐸", "cara": (120, 200, 90),  "detalle": (200, 240, 160), "orejas": "ojos_altos"},
    "cerdo":  {"nombre": "Cerdo",  "emoji": "🐷", "cara": (250, 170, 185), "detalle": (255, 205, 215), "orejas": "triangulo"},
    "oso":    {"nombre": "Oso",    "emoji": "🐻", "cara": (150, 100, 70),  "detalle": (215, 175, 135), "orejas": "redondas"},
    "conejo": {"nombre": "Conejo", "emoji": "🐰", "cara": (235, 235, 240), "detalle": (255, 200, 210), "orejas": "largas"},
    "pollito": {"nombre": "Pollito", "emoji": "🐥", "cara": (255, 214, 70), "detalle": (255, 150, 40), "orejas": "copete"},
    "panda":  {"nombre": "Panda",  "emoji": "🐼", "cara": (250, 250, 250), "detalle": (40, 40, 45),    "orejas": "redondas_negras"},
}
SPECIES: list[str] = list(ANIMAL_CATALOG)

_INK = (45, 40, 50)
_SUPERSAMPLE = 4
_sprite_cache: dict[tuple[str, int], np.ndarray] = {}


def _draw_face(d: ImageDraw.ImageDraw, s: int, props: dict) -> None:
    """Dibuja una carita de animal en un lienzo de s×s píxeles."""
    face, extra, ears = props["cara"], props["detalle"], props["orejas"]
    c = s / 2
    r = s * 0.34
    o = max(2, s // 40)  # grosor del contorno

    def ellipse(cx, cy, rx, ry, fill, outline=_INK):
        d.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=fill, outline=outline, width=o)

    # Orejas (detrás de la cabeza)
    if ears == "triangulo":
        for sx in (-1, 1):
            pts = [(c + sx * r * 0.95, c - r * 0.35), (c + sx * r * 0.85, c - r * 1.25), (c + sx * r * 0.2, c - r * 0.85)]
            d.polygon(pts, fill=face, outline=_INK, width=o)
    elif ears == "caidas":
        for sx in (-1, 1):
            ellipse(c + sx * r * 0.95, c - r * 0.1, r * 0.32, r * 0.62, extra)
    elif ears in ("redondas", "redondas_negras"):
        col = (40, 40, 45) if ears == "redondas_negras" else face
        for sx in (-1, 1):
            ellipse(c + sx * r * 0.75, c - r * 0.8, r * 0.33, r * 0.33, col)
    elif ears == "largas":
        for sx in (-1, 1):
            ellipse(c + sx * r * 0.38, c - r * 0.95, r * 0.2, r * 0.5, face)
            ellipse(c + sx * r * 0.38, c - r * 0.92, r * 0.09, r * 0.36, extra, outline=None)
    elif ears == "ojos_altos":
        for sx in (-1, 1):
            ellipse(c + sx * r * 0.5, c - r * 0.8, r * 0.33, r * 0.33, face)
    elif ears == "copete":
        for k in (-1, 0, 1):
            ellipse(c + k * r * 0.18, c - r * 1.05, r * 0.1, r * 0.22, face)

    # Cabeza
    ellipse(c, c, r, r * 0.95, face)

    # Ojos
    eye_y = c - r * 0.15
    for sx in (-1, 1):
        ex = c + sx * r * 0.38
        if ears == "redondas_negras":  # manchas del panda
            ellipse(ex, eye_y, r * 0.22, r * 0.27, (40, 40, 45), outline=None)
            ellipse(ex, eye_y, r * 0.08, r * 0.08, (255, 255, 255), outline=None)
        elif ears == "ojos_altos":
            ellipse(c + sx * r * 0.5, c - r * 0.8, r * 0.18, r * 0.18, (255, 255, 255))
            ellipse(c + sx * r * 0.5, c - r * 0.78, r * 0.08, r * 0.08, _INK, outline=None)
        else:
            ellipse(ex, eye_y, r * 0.09, r * 0.11, _INK, outline=None)
            ellipse(ex + r * 0.03, eye_y - r * 0.04, r * 0.03, r * 0.03, (255, 255, 255), outline=None)

    # Mejillas
    for sx in (-1, 1):
        ellipse(c + sx * r * 0.62, c + r * 0.2, r * 0.13, r * 0.08, (255, 140, 150), outline=None)

    # Hocico / pico / sonrisa
    if ears == "copete":
        d.polygon([(c - r * 0.18, c + r * 0.05), (c + r * 0.18, c + r * 0.05), (c, c + r * 0.32)],
                  fill=extra, outline=_INK, width=o)
    elif ears == "triangulo" and props["nombre"] == "Cerdo":
        ellipse(c, c + r * 0.25, r * 0.3, r * 0.2, extra)
        for sx in (-1, 1):
            ellipse(c + sx * r * 0.1, c + r * 0.25, r * 0.05, r * 0.07, _INK, outline=None)
    elif ears == "ojos_altos":
        d.arc((c - r * 0.45, c - r * 0.1, c + r * 0.45, c + r * 0.45), 20, 160, fill=_INK, width=o)
    else:
        if ears in ("caidas", "redondas"):
            ellipse(c, c + r * 0.3, r * 0.32, r * 0.24, extra, outline=None)
        ellipse(c, c + r * 0.18, r * 0.1, r * 0.07, _INK, outline=None)
        d.arc((c - r * 0.18, c + r * 0.15, c, c + r * 0.4), 0, 160, fill=_INK, width=o)
        d.arc((c, c + r * 0.15, c + r * 0.18, c + r * 0.4), 20, 180, fill=_INK, width=o)


def get_sprite(species: str, size_px: int) -> np.ndarray:
    """Sprite RGBA (size×size×4). Se dibuja a 4× y se reduce → bordes suaves."""
    size_px = max(8, int(size_px))
    key = (species, size_px)
    if key not in _sprite_cache:
        big = size_px * _SUPERSAMPLE
        img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
        _draw_face(ImageDraw.Draw(img), big, ANIMAL_CATALOG[species])
        img = img.resize((size_px, size_px), Image.LANCZOS)
        _sprite_cache[key] = np.asarray(img).copy()
    return _sprite_cache[key]


@dataclass
class Animal:
    uid: int
    species: str
    x: float
    y: float
    vx: float
    vy: float
    radius: float           # en unidades de alto
    born_t: float           # tiempo de juego en que apareció
    lifetime: float
    is_target: bool
    captured_t: float | None = None
    meta: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return ANIMAL_CATALOG[self.species]["nombre"]

    def remaining(self, t: float) -> float:
        return max(0.0, self.born_t + self.lifetime - t)

    def distance_to(self, x: float, y: float, aspect: float) -> float:
        return math.hypot((self.x - x) * aspect, self.y - y)


class AnimalManager:
    """Crea, mueve y retira los animales de la ronda actual."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.active: list[Animal] = []
        self._ids = itertools.count(1)

    def clear(self) -> None:
        self.active.clear()

    @property
    def target(self) -> Animal | None:
        return next((a for a in self.active if a.is_target), None)

    def _free_position(self, radius: float, aspect: float,
                       avoid: list[tuple[float, float]]) -> tuple[float, float]:
        """Busca un lugar lejos de las manos y de otros animales."""
        margin_y = radius + 0.05
        margin_x = margin_y / aspect
        best, best_score = (0.5, 0.5), -1.0
        for _ in range(40):
            x = float(self.rng.uniform(margin_x, 1 - margin_x))
            y = float(self.rng.uniform(margin_y + 0.08, 1 - margin_y))  # 0,08: barra superior
            dists = [math.hypot((x - ax) * aspect, y - ay) for ax, ay in avoid] or [9.0]
            score = min(dists)
            if score >= config.MIN_SPAWN_DISTANCE:
                return x, y
            if score > best_score:
                best, best_score = (x, y), score
        return best

    def spawn_round(self, t: float, level_cfg: dict, cursors: list[tuple[float, float]],
                    aspect: float) -> Animal:
        """Nueva ronda: un objetivo + distractores de especies distintas."""
        self.clear()
        n = 1 + level_cfg["distractores"]
        chosen = list(self.rng.choice(SPECIES, size=min(n, len(SPECIES)), replace=False))
        avoid = list(cursors)
        for i, sp in enumerate(chosen):
            x, y = self._free_position(level_cfg["radio"], aspect, avoid)
            angle = float(self.rng.uniform(0, 2 * math.pi))
            speed = level_cfg["velocidad"]
            animal = Animal(
                uid=next(self._ids), species=str(sp), x=x, y=y,
                vx=math.cos(angle) * speed / aspect, vy=math.sin(angle) * speed,
                radius=level_cfg["radio"], born_t=t, lifetime=level_cfg["vida_s"],
                is_target=(i == 0),
            )
            self.active.append(animal)
            avoid.append((x, y))
        return self.active[0]

    def update(self, dt: float, aspect: float) -> None:
        """Mueve los animales y los hace rebotar en los bordes."""
        for a in self.active:
            if a.captured_t is not None:
                continue
            a.x += a.vx * dt
            a.y += a.vy * dt
            mx, my = a.radius / aspect, a.radius
            if a.x < mx or a.x > 1 - mx:
                a.vx = -a.vx
                a.x = min(max(a.x, mx), 1 - mx)
            if a.y < my + 0.08 or a.y > 1 - my:
                a.vy = -a.vy
                a.y = min(max(a.y, my + 0.08), 1 - my)
