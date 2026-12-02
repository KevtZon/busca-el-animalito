"""
app.py — Integración y ejecución principal de «Busca el animalito».

Flujo de cada fotograma (≈10 por segundo):
  cámara del navegador ─► Gradio (numpy RGB, en memoria)
     ─► vision.get_detector().detect()      MediaPipe: 21 landmarks por mano
     ─► GameEngine.step()                   calibración, seguimiento y reglas
     ─► Renderer.render()                   dibujo del área de juego
     ─► interface.hud_html()                panel de estado
  y, al terminar la partida, DataManager.create_record() guarda SOLO números.

Ejecución:
  python app.py            → servidor local en http://127.0.0.1:7860
  python app.py --share    → además crea el enlace público *.gradio.live
"""

from __future__ import annotations

import argparse
import os
import logging
import time
import traceback
from collections import deque

import cv2
import gradio as gr
import numpy as np

import config
import interface as ui
import vision
from animals import ANIMAL_CATALOG
from data_manager import DataManager
from game_engine import GameEngine, Phase
from render import Renderer

log = logging.getLogger("busca_el_animalito")

DATA = DataManager()      # compartido: un solo archivo de resultados
RENDERER = Renderer()     # sin estado: se puede compartir


class GameSession:
    """Estado de UN jugador (cada pestaña del navegador tiene el suyo)."""

    def __init__(self) -> None:
        self.engine = GameEngine()
        self.detector = None                                 # se crea al primer fotograma
        self.frame_times: deque[float] = deque(maxlen=20)   # para medir fps
        self.last_hud = ""
        self.last_hud_t = 0.0
        self.last_record: dict | None = None
        self.last_found: dict[str, int] = {}
        self.results_dirty = False
        self.error: str | None = None

    # -------------------------------------------------------------- fotograma
    def _get_detector(self):
        """Detector propio en modo VIDEO; si falla, el compartido (modo IMAGE)."""
        if self.detector is None:
            try:
                self.detector = vision.create_session_detector()
            except Exception as exc:
                log.warning("Sin detector de sesión (%s); se usa el compartido", exc)
                self.detector = vision.get_detector()
        return self.detector

    def close(self) -> None:
        """Libera MediaPipe cuando el jugador cierra la pestaña."""
        if self.detector is not None and self.detector is not vision._shared:
            self.detector.close()
        self.detector = None

    def process(self, frame: np.ndarray) -> np.ndarray:
        now = time.monotonic()
        self.frame_times.append(now)
        frame = downscale(frame)
        try:
            hands = self._get_detector().detect(frame, now)
            self.error = None
        except Exception as exc:  # p. ej. modelo no descargado
            log.error("Fallo de detección: %s\n%s", exc, traceback.format_exc())
            self.error = f"No se pudo ejecutar MediaPipe: {exc}"
            hands = []
        aspect = frame.shape[1] / frame.shape[0]
        self.engine.step(now, hands, aspect)
        self.finalize_if_needed()
        return RENDERER.render(frame, self.engine, now)

    def finalize_if_needed(self) -> None:
        metrics = self.engine.consume_finished()
        if metrics is not None:
            self.last_record = DATA.create_record(metrics, time.time())
            self.last_found = dict(self.engine.found_by_species)
            self.results_dirty = True

    @property
    def fps(self) -> float:
        if len(self.frame_times) < 2:
            return 0.0
        span = self.frame_times[-1] - self.frame_times[0]
        return (len(self.frame_times) - 1) / span if span > 0 else 0.0

    def view(self) -> dict:
        e = self.engine
        target = e.animals.target
        st = e.calib_status
        lvl_progress = 1.0 if e.level >= config.MAX_LEVEL else \
            (e.stats["aciertos"] % config.CAPTURES_PER_LEVEL) / config.CAPTURES_PER_LEVEL
        return {
            "fase": e.phase.value,
            "manos": len(e.observations),
            "fps": self.fps,
            "error": self.error,
            "calib_progreso": st.progress if st else 0.0,
            "calib_mensaje": st.message if st else "Activa la cámara (botón ●) y muestra tu mano.",
            "objetivo": (ANIMAL_CATALOG[target.species]["emoji"], target.name) if target else None,
            "stats": e.stats,
            "tiempo": e.time_left,
            "nivel": e.level,
            "nivel_nombre": e.level_cfg["nombre"],
            "progreso_nivel": lvl_progress,
            "recientes": list(e.recent),
            "comodines": e.undo_tokens,
            "pausa": e.paused and e.phase == Phase.JUGANDO,
        }


def downscale(frame: np.ndarray, width: int = config.PROCESS_WIDTH) -> np.ndarray:
    """Reduce el fotograma una sola vez: detección, dibujo y envío trabajan
    con la imagen pequeña (menos cómputo y menos datos por la red)."""
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    return cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def close_session(s) -> None:
    if isinstance(s, GameSession):
        s.close()


def hud_update(s: "GameSession", force: bool = False):
    """Reenvía el panel solo si cambió y como máximo ~3 veces por segundo."""
    now = time.monotonic()
    if not force and now - s.last_hud_t < config.HUD_MIN_INTERVAL_S:
        return gr.skip()
    html = ui.hud_html(s.view())
    if not force and html == s.last_hud:
        return gr.skip()
    s.last_hud, s.last_hud_t = html, now
    return html


# ------------------------------------------------------------------ manejadores
def _session(s: GameSession | None) -> GameSession:
    return s if isinstance(s, GameSession) else GameSession()


def empty_view() -> dict:
    return GameSession().view()


def history_df():
    return DATA.dataframe()


def on_frame(frame, s):
    s = _session(s)
    if frame is None:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), s
    stage = ui.stage_html(s.process(frame), config.OUTPUT_JPEG_QUALITY)
    if s.results_dirty:
        s.results_dirty = False
        return (stage, hud_update(s, force=True), ui.results_html(s.last_record, s.last_found),
                DATA.dataframe(), gr.Tabs(selected="resultados"), s)
    return stage, hud_update(s), gr.skip(), gr.skip(), gr.skip(), s


def on_start(s):
    s = _session(s)
    s.engine.start_calibration()
    return (gr.Tabs(selected="jugar"), ui.hud_html(s.view()),
            "Activa la cámara con el botón ● y coloca tu mano en el recuadro.", s)


def on_recalibrate(s):
    s = _session(s)
    s.engine.start_calibration()
    return ui.hud_html(s.view()), "Calibración reiniciada.", s


def on_new_game(s):
    s = _session(s)
    s.engine.new_game()
    return ui.hud_html(s.view()), "¡Nueva partida!", s


def on_play_again(s):
    s = _session(s)
    s.engine.new_game()
    return gr.Tabs(selected="jugar"), ui.hud_html(s.view()), "¡A jugar otra vez!", s


def on_stop(s):
    s = _session(s)
    s.engine.force_finish()
    s.finalize_if_needed()
    return ui.hud_html(s.view()), "Partida terminada. Revisa la pestaña Resultados.", s


def on_undo(s):
    s = _session(s)
    _, msg = s.engine.undo_last_error()
    return ui.hud_html(s.view()), msg, s


def on_export_json():
    return [str(DATA.export_json())]


def on_export_csv():
    return [str(DATA.export_csv())]


def build() -> gr.Blocks:
    import sys
    return ui.create_ui(sys.modules[__name__])  # este módulo expone los manejadores


# Tema claro forzado: si el navegador o Colab están en modo oscuro, Gradio
# pondría letras claras sobre nuestros fondos claros (texto ilegible). Por eso
# los colores «_dark» son iguales a los claros y FORCE_LIGHT_JS fija ?__theme=light.
_C = dict(
    body_background_fill="#F1F8E9", body_text_color="#1B2A1B",
    body_text_color_subdued="#4E5D4E", background_fill_primary="#FFFFFF",
    background_fill_secondary="#F6FBF2", block_background_fill="#FFFFFF",
    block_border_color="#C8E6C9", block_label_text_color="#1B5E20",
    block_label_background_fill="#E8F5E9", block_title_text_color="#1B5E20",
    border_color_primary="#C8E6C9", button_secondary_background_fill="#FFFFFF",
    button_secondary_text_color="#1B5E20", button_secondary_border_color="#A5D6A7",
    button_primary_background_fill="#2E7D32", button_primary_text_color="#FFFFFF",
    button_cancel_background_fill="#C62828", button_cancel_text_color="#FFFFFF",
    table_even_background_fill="#FFFFFF", table_odd_background_fill="#F6FBF2",
)
THEME = gr.themes.Soft(primary_hue="green", secondary_hue="amber",
                       font=gr.themes.GoogleFont("Nunito")).set(
    **_C, **{f"{k}_dark": v for k, v in _C.items()})
FORCE_LIGHT_JS = """() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light'); window.location.replace(u.href);
  }
}"""


def launch_app(share: bool = False, port: int | None = None, debug: bool = False,
               host: str | None = None):
    """Carga MediaPipe UNA vez, construye la interfaz y la publica.

    share=True pide a Gradio un túnel público https://xxxx.gradio.live
    (temporal: funciona mientras el proceso siga vivo)."""
    vision.ensure_model()                   # descarga el modelo antes de abrir la web
    demo = build()
    demo.queue(default_concurrency_limit=None)
    demo.launch(share=share, server_name=host, server_port=port, debug=debug, theme=THEME,
                css=ui.CSS, js=FORCE_LIGHT_JS, show_error=True)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Busca el animalito")
    parser.add_argument("--share", action="store_true", help="crear enlace público gradio.live")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"),
                        help="0.0.0.0 para un servidor en la nube (Render, Hugging Face)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    launch_app(share=args.share, port=args.port, host=args.host)


if __name__ == "__main__":
    main()
