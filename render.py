"""
render.py — Dibuja el estado del juego sobre el fotograma de la cámara.

Separación procesamiento/renderizado: este módulo solo LEE el estado del
GameEngine; nunca lo modifica. Las formas se dibujan con OpenCV (rápido,
con antialiasing) y los textos con Pillow, porque OpenCV no soporta tildes
ni la «ñ». Todos los textos de un fotograma se dibujan en una sola pasada.
"""

from __future__ import annotations

import math
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config
from animals import ANIMAL_CATALOG, get_sprite
from game_engine import GameEngine, Phase

# Paleta (RGB)
GREEN = (76, 175, 80)
LEAF = (46, 125, 50)
GOLD = (255, 193, 7)
RED = (229, 57, 53)
WHITE = (255, 255, 255)
INK = (38, 50, 56)
HAND_COLORS = {"Left": (33, 150, 243), "Right": (255, 112, 67)}

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


@lru_cache(maxsize=16)
def _font(size: int) -> ImageFont.ImageFont:
    candidates = []
    try:
        import matplotlib
        candidates.append(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf")
    except Exception:
        pass
    candidates += [Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                   Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


class _TextLayer:
    """Acumula textos y los dibuja todos juntos con Pillow."""

    def __init__(self) -> None:
        self.items: list[tuple] = []

    def add(self, text, xy, size, color=WHITE, anchor="mm", stroke=INK, stroke_w=None):
        self.items.append((text, xy, size, color, anchor, stroke, stroke_w))

    def draw(self, frame: np.ndarray) -> np.ndarray:
        if not self.items:
            return frame
        img = Image.fromarray(frame)
        d = ImageDraw.Draw(img)
        for text, xy, size, color, anchor, stroke, sw in self.items:
            sw = max(1, size // 10) if sw is None else sw
            d.text(xy, text, font=_font(int(size)), fill=color, anchor=anchor,
                   stroke_width=sw if stroke else 0, stroke_fill=stroke)
        return np.asarray(img).copy()


def _blend_sprite(frame: np.ndarray, sprite: np.ndarray, cx: int, cy: int) -> None:
    """Pega un sprite RGBA centrado en (cx, cy), recortando en los bordes."""
    h, w = sprite.shape[:2]
    x0, y0 = cx - w // 2, cy - h // 2
    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + w, frame.shape[1]), min(y0 + h, frame.shape[0])
    if fx0 >= fx1 or fy0 >= fy1:
        return
    sp = sprite[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    alpha = sp[..., 3:4].astype(np.float32) / 255.0
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (sp[..., :3] * alpha + roi * (1 - alpha)).astype(np.uint8)


def _overlay_rect(frame, p1, p2, color, alpha):
    x1, y1 = max(p1[0], 0), max(p1[1], 0)
    x2, y2 = min(p2[0], frame.shape[1]), min(p2[1], frame.shape[0])
    if x1 >= x2 or y1 >= y2:
        return
    roi = frame[y1:y2, x1:x2]
    frame[y1:y2, x1:x2] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


class Renderer:
    def __init__(self) -> None:
        self._tint: dict[tuple, np.ndarray] = {}   # velo precalculado por tamaño

    def render(self, frame: np.ndarray, engine: GameEngine, now: float | None = None) -> np.ndarray:
        now = time.monotonic() if now is None else now
        out = frame[..., :3].copy()
        H, W = out.shape[:2]
        # Velo claro: mejora el contraste de los dibujos sobre cualquier fondo.
        tint = self._tint.get(out.shape)
        if tint is None:
            tint = self._tint[out.shape] = np.full_like(out, (236, 248, 236))
        out = cv2.addWeighted(out, 0.82, tint, 0.18, 0)
        text = _TextLayer()
        u = H / 100.0  # 1 % del alto: tamaños relativos a la resolución

        phase = engine.phase
        if phase == Phase.INICIO:
            _overlay_rect(out, (0, 0), (W, H), (255, 255, 255), 0.35)
            text.add("Busca el animalito", (W / 2, H / 2 - 6 * u), int(9 * u), GOLD)
            text.add("Pulsa «Comenzar» en la pestaña Inicio", (W / 2, H / 2 + 6 * u), int(4.5 * u))
        elif phase == Phase.CALIBRACION:
            self._calibration(out, engine, text, now, u)
        else:
            self._playfield(out, engine, text, now, u)
            if phase == Phase.CUENTA and engine.countdown_end is not None:
                n = max(1, math.ceil(engine.countdown_end - now))
                _overlay_rect(out, (0, 0), (W, H), (255, 255, 255), 0.25)
                text.add(str(n), (W / 2, H / 2), int(30 * u), GOLD, stroke_w=int(1.2 * u))
                text.add("¡Prepárate!", (W / 2, H / 2 + 20 * u), int(6 * u))
            elif phase == Phase.JUGANDO and engine.paused:
                _overlay_rect(out, (0, 0), (W, H), (20, 30, 20), 0.45)
                text.add("Pausa", (W / 2, H / 2 - 6 * u), int(10 * u), GOLD)
                text.add("Muestra tu mano a la cámara para continuar", (W / 2, H / 2 + 6 * u), int(4.5 * u))
            elif phase == Phase.FIN:
                _overlay_rect(out, (0, 0), (W, H), (255, 255, 255), 0.55)
                text.add("¡Partida terminada!", (W / 2, H / 2 - 10 * u), int(9 * u), GOLD)
                text.add(f"{engine.stats['puntuacion']} puntos", (W / 2, H / 2 + 3 * u), int(8 * u), GREEN)
                text.add("Mira tus estadísticas en la pestaña Resultados", (W / 2, H / 2 + 15 * u), int(4 * u))
        return text.draw(out)

    # -------------------------------------------------------- calibración
    def _calibration(self, out, engine, text, now, u):
        H, W = out.shape[:2]
        st = engine.calib_status
        x1, y1, x2, y2 = config.CALIB_ZONE
        p1, p2 = (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H))
        ok = st is not None and st.hand_in_zone
        cv2.rectangle(out, p1, p2, GREEN if ok else WHITE, max(2, int(0.8 * u)), cv2.LINE_AA)

        for obs in engine.observations:   # esqueleto de la mano (indicador de detección)
            pts = [(int(x * W), int(y * H)) for x, y, _ in obs.landmarks]
            col = HAND_COLORS.get(obs.handedness, GOLD)
            for a, b in HAND_CONNECTIONS:
                cv2.line(out, pts[a], pts[b], col, max(2, int(0.5 * u)), cv2.LINE_AA)
            for p in pts:
                cv2.circle(out, p, max(2, int(0.6 * u)), WHITE, -1, cv2.LINE_AA)

        if st is not None and engine.observations:
            hand = max(engine.observations, key=lambda o: o.scale)
            cx, cy = int(hand.palm[0] * W), int(hand.palm[1] * H)
            r = int(9 * u)
            cv2.circle(out, (cx, cy), r, WHITE, max(2, int(0.5 * u)), cv2.LINE_AA)
            cv2.ellipse(out, (cx, cy), (r, r), -90, 0, int(360 * st.progress), GREEN,
                        max(3, int(1.2 * u)), cv2.LINE_AA)

        _overlay_rect(out, (0, 0), (W, int(12 * u)), (255, 255, 255), 0.75)
        text.add("Calibración", (W / 2, 4 * u), int(4.2 * u), LEAF, stroke=None)
        msg = st.message if st else "Activa la cámara y muestra tu mano abierta"
        text.add(msg, (W / 2, 9 * u), int(3.6 * u), INK, stroke=None)

    # ------------------------------------------------------------- juego
    def _playfield(self, out, engine, text, now, u):
        H, W = out.shape[:2]
        pt = engine.play_time
        for a in engine.animals.active:
            cx, cy = int(a.x * W), int(a.y * H)
            age = pt - a.born_t
            pop = min(1.0, 0.4 + age / 0.25 * 0.6)       # animación de aparición
            size = int(2 * a.radius * H * 1.55 * pop)  # la cara ocupa ≈68 % del sprite
            if a.is_target:
                pulse = 1.0 + 0.08 * math.sin(now * 8)
                rr = int(a.radius * H * 1.25 * pulse)
                cv2.circle(out, (cx, cy), rr, GOLD, max(3, int(0.9 * u)), cv2.LINE_AA)
                frac = a.remaining(pt) / a.lifetime
                cv2.ellipse(out, (cx, cy), (rr + int(1.5 * u), rr + int(1.5 * u)), -90, 0,
                            int(360 * frac), WHITE, max(2, int(0.6 * u)), cv2.LINE_AA)
            _blend_sprite(out, get_sprite(a.species, size), cx, cy)

        for e in engine.effects:                         # efectos de éxito y error
            k = (now - e.t) / config.EFFECT_DURATION_S
            ex, ey = int(e.x * W), int(e.y * H)
            if e.kind == "nivel":
                text.add(e.text, (W / 2, H / 2), int((9 + 3 * k) * u), GOLD, stroke_w=int(0.8 * u))
                continue
            color = {"acierto": GREEN, "error": RED}.get(e.kind, (158, 158, 158))
            cv2.circle(out, (ex, ey), int((8 + 14 * k) * u), color, max(2, int((1.5 - k) * u)), cv2.LINE_AA)
            text.add(e.text, (ex, ey - (8 + 10 * k) * u), int(6 * u), color, stroke=WHITE)

        for key, (gx, gy) in engine.cursors.items():     # cursor «huellita»
            cx, cy = int(gx * W), int(gy * H)
            col = HAND_COLORS.get(key, GOLD)
            r = int(3.2 * u)
            cv2.circle(out, (cx, cy + r // 3), r, WHITE, -1, cv2.LINE_AA)
            cv2.circle(out, (cx, cy + r // 3), int(r * 0.8), col, -1, cv2.LINE_AA)
            for dx, dy in ((-1.0, -1.1), (-0.35, -1.55), (0.35, -1.55), (1.0, -1.1)):
                cv2.circle(out, (int(cx + dx * r), int(cy + dy * r)), int(r * 0.38), col, -1, cv2.LINE_AA)

        # Barra superior: objetivo, tiempo restante, puntos y nivel.
        bar_h = int(9 * u)
        _overlay_rect(out, (0, 0), (W, bar_h), (255, 255, 255), 0.8)
        frac = engine.time_left / config.GAME_DURATION_S
        cv2.rectangle(out, (0, bar_h - int(1.2 * u)), (int(W * frac), bar_h), GREEN, -1)
        target = engine.animals.target
        if target is not None:
            icon = get_sprite(target.species, int(7 * u))
            _blend_sprite(out, icon, int(5 * u), int(4.2 * u))
            text.add(f"Busca: {target.name}", (int(10 * u), int(4.2 * u)), int(4 * u), LEAF, "lm", None)
        text.add(f"{engine.time_left:4.0f} s   ★ {engine.stats['puntuacion']}   Nivel {engine.level}",
                 (W - int(2 * u), int(4.2 * u)), int(3.8 * u), INK, "rm", None)
