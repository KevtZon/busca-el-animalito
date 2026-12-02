"""
interface.py — Interfaz web con Gradio (Blocks).

Aquí solo hay presentación: estructura de pantallas, estilos y plantillas
HTML. No hay reglas del juego; los botones llaman a funciones de app.py.

Pantallas (pestañas):
  1. Inicio       — nombre, logotipo, descripción, instrucciones, «Comenzar».
  2. Jugar        — fase de Calibración y fase de Juego. Comparten la misma
                    cámara para no pedir permiso dos veces; el panel lateral
                    cambia según la fase.
  3. Resultados   — tarjeta de la partida, historial (DataFrame) y descargas.
"""

from __future__ import annotations

import base64
import html

import cv2
import gradio as gr
import numpy as np

import config
from animals import ANIMAL_CATALOG

LOGO_SVG = """
<svg viewBox="0 0 120 120" width="92" height="92" aria-label="Logotipo Busca el animalito">
  <circle cx="60" cy="60" r="56" fill="#E8F5E9" stroke="#43A047" stroke-width="5"/>
  <path d="M30 88 C 34 60, 60 46, 92 40 C 84 66, 64 86, 30 88 Z" fill="#81C784"/>
  <path d="M34 84 C 52 72, 68 60, 86 46" stroke="#2E7D32" stroke-width="3" fill="none"/>
  <g fill="#FF8F00">
    <ellipse cx="60" cy="70" rx="15" ry="12"/>
    <circle cx="43" cy="52" r="6.5"/><circle cx="54" cy="44" r="6.5"/>
    <circle cx="67" cy="44" r="6.5"/><circle cx="78" cy="52" r="6.5"/>
  </g>
</svg>
"""

CSS = """
.gradio-container {background: linear-gradient(180deg,#F1F8E9 0%,#FFFDE7 100%) !important;
                   color:#1B2A1B !important;}
.card,.hero,.step,.kpi {color:#263238}
.card small,.kpi small {color:#455A64 !important}
/* Pestañas: texto oscuro y grande; la seleccionada en verde con letra blanca */
button[role="tab"] {color:#1B5E20 !important;font-weight:800 !important;font-size:1.05rem !important;
                    background:#FFFFFF !important;border-radius:12px 12px 0 0 !important;opacity:1 !important}
button[role="tab"][aria-selected="true"] {background:#2E7D32 !important;color:#FFFFFF !important}
.prose, .prose p, .prose li, .prose h3, .md {color:#1B2A1B !important}
.hero {background:#fff;border-radius:24px;padding:28px;box-shadow:0 6px 24px rgba(46,125,50,.12);
       display:flex;gap:24px;align-items:center;flex-wrap:wrap}
.hero h1 {margin:0;font-size:2.4rem;color:#2E7D32}
.hero p {margin:.4rem 0 0;font-size:1.1rem;color:#455A64}
.card {background:#fff;border-radius:18px;padding:16px 18px;box-shadow:0 4px 16px rgba(0,0,0,.06);margin-bottom:10px}
.steps {display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:14px}
.step {background:#fff;border-radius:18px;padding:14px;border:2px solid #C8E6C9}
.step b {color:#2E7D32;font-size:1.05rem}
.badge {display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;font-size:.85rem}
.b-cal {background:#E3F2FD;color:#1565C0}.b-play{background:#E8F5E9;color:#2E7D32}
.b-fin {background:#FFF8E1;color:#F57F17}.b-wait{background:#ECEFF1;color:#455A64}
.target {display:flex;align-items:center;gap:12px}
.target .emo {font-size:3rem;line-height:1}
.target .name {font-size:1.5rem;font-weight:800;color:#1B5E20}
.grid {display:grid;grid-template-columns:1fr 1fr;gap:8px}
.kpi {background:#F9FBE7;border-radius:14px;padding:8px 10px}
.kpi small {color:#607D8B;display:block}.kpi span{font-size:1.35rem;font-weight:800;color:#263238}
.bar {height:12px;background:#E0E0E0;border-radius:999px;overflow:hidden;margin-top:4px}
.bar > div {height:100%;background:linear-gradient(90deg,#66BB6A,#FFCA28)}
.events {font-size:.92rem;color:#37474F;margin:0;padding-left:18px}
.msg {font-size:1.05rem;font-weight:700;color:#1565C0}
.res-big {font-size:3rem;font-weight:900;color:#2E7D32;margin:0}
.species {font-size:1.6rem;letter-spacing:4px}
.stage {width:100%;aspect-ratio:4/3;border-radius:22px;overflow:hidden;background:#C8E6C9;
        box-shadow:0 6px 24px rgba(46,125,50,.18);display:flex;align-items:center;justify-content:center}
.stage img {width:100%;height:100%;object-fit:contain;display:block}
@media (max-width: 720px){ .hero h1{font-size:1.8rem} .target .emo{font-size:2.2rem} }
"""

PHASE_LABEL = {
    "inicio": ("b-wait", "Pantalla de inicio"),
    "calibracion": ("b-cal", "Pantalla 2 · Calibración"),
    "cuenta_regresiva": ("b-cal", "Calibración lista · Cuenta regresiva"),
    "jugando": ("b-play", "Pantalla 3 · Juego"),
    "fin": ("b-fin", "Partida terminada"),
}


def stage_html(frame_rgb: np.ndarray | None, quality: int = 80) -> str:
    """Convierte el fotograma renderizado en un <img> JPEG en memoria."""
    if frame_rgb is None:
        return ('<div class="stage"><div style="text-align:center;color:#2E7D32;font-size:1.2rem">'
                f'{LOGO_SVG}<br>Activa tu cámara con el botón ● para ver el área de juego</div></div>')
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return stage_html(None)
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f'<div class="stage"><img alt="Área de juego" src="data:image/jpeg;base64,{b64}"></div>'


def home_html() -> str:
    animals = " ".join(p["emoji"] for p in ANIMAL_CATALOG.values())
    return f"""
<div class="hero">{LOGO_SVG}
  <div style="flex:1;min-width:260px">
    <h1>Busca el animalito</h1>
    <p>Un juego educativo controlado con tus manos. La cámara y <b>MediaPipe Hands</b>
       siguen tu palma en tiempo real: muévela para atrapar al animal que se te pide.</p>
    <p class="species">{animals}</p>
  </div>
</div>
<div class="steps">
  <div class="step"><b>1 · Activa la cámara</b><br>En la pestaña <i>Jugar</i>, pulsa el botón de
       grabar de la cámara y acepta el permiso del navegador.</div>
  <div class="step"><b>2 · Calibra</b><br>Pon la mano abierta dentro del recuadro verde y quédate
       quieto un segundo.</div>
  <div class="step"><b>3 · Atrapa</b><br>Lleva tu huellita hasta el animal con anillo dorado.
       ¡Cuidado con los demás!</div>
  <div class="step"><b>4 · Mejora</b><br>Cada {config.CAPTURES_PER_LEVEL} capturas subes de nivel:
       animales más pequeños, rápidos y fugaces.</div>
</div>
<div class="card" style="margin-top:12px">⏱️ Partida de {config.GAME_DURATION_S} s ·
  🎯 meta: {config.GOAL_CAPTURES} animales · 🔒 Privacidad: no se guardan fotos ni videos,
  solo números de la partida.</div>
"""


def hud_html(view: dict) -> str:
    """Panel lateral con el estado de la partida (se actualiza cada fotograma)."""
    cls, label = PHASE_LABEL.get(view["fase"], ("b-wait", view["fase"]))
    hands = view["manos"]
    hand_txt = "🖐️ " * hands if hands else "🚫 sin manos"
    parts = [f'<div class="card"><span class="badge {cls}">{label}</span>'
             f'<span style="float:right">{hand_txt} · {view["fps"]:.0f} fps</span></div>']

    if view.get("error"):
        parts.append(f'<div class="card msg" style="color:#C62828">{html.escape(view["error"])}</div>')

    if view["fase"] == "calibracion":
        pct = int(view["calib_progreso"] * 100)
        parts.append(f'<div class="card"><div class="msg">{html.escape(view["calib_mensaje"])}</div>'
                     f'<div class="bar"><div style="width:{pct}%"></div></div>'
                     f'<small>Estabilidad de la calibración: {pct}%</small><ol class="events">'
                     '<li>Abre la mano con la palma hacia la cámara.</li>'
                     '<li>Colócala dentro del recuadro verde.</li>'
                     '<li>Quédate quieto hasta completar el círculo.</li></ol></div>')
    elif view["fase"] in ("cuenta_regresiva", "jugando", "fin"):
        if view["objetivo"]:
            emo, name = view["objetivo"]
            parts.append(f'<div class="card target"><span class="emo">{emo}</span>'
                         f'<div><small>Busca a:</small><div class="name">{name}</div></div></div>')
        s = view["stats"]
        parts.append(
            '<div class="card grid">'
            f'<div class="kpi"><small>Puntos</small><span>{s["puntuacion"]}</span></div>'
            f'<div class="kpi"><small>Tiempo</small><span>{view["tiempo"]:.0f} s</span></div>'
            f'<div class="kpi"><small>Nivel</small><span>{view["nivel"]} · {view["nivel_nombre"]}</span></div>'
            f'<div class="kpi"><small>Racha</small><span>🔥 {s["racha"]}</span></div>'
            f'<div class="kpi"><small>Atrapados</small><span>{s["animales_atrapados"]}/{config.GOAL_CAPTURES}</span></div>'
            f'<div class="kpi"><small>Errores</small><span>{s["errores"]}</span></div></div>')
        lvl = int(100 * view["progreso_nivel"])
        goal = int(100 * s["animales_atrapados"] / config.GOAL_CAPTURES)
        parts.append(f'<div class="card"><small>Progreso al siguiente nivel</small>'
                     f'<div class="bar"><div style="width:{lvl}%"></div></div>'
                     f'<small>Progreso de la partida</small><div class="bar"><div style="width:{goal}%"></div></div>'
                     f'<small>Comodín deshacer: {"1 disponible" if view["comodines"] else "usado"}</small></div>')
        if view["recientes"]:
            items = "".join(f"<li>{html.escape(e)}</li>" for e in reversed(view["recientes"]))
            parts.append(f'<div class="card"><small>Últimos eventos</small><ul class="events">{items}</ul></div>')
        if view["pausa"]:
            parts.append('<div class="card msg">⏸️ Pausa: muestra tu mano para continuar.</div>')
    else:
        parts.append('<div class="card">Pulsa <b>Comenzar</b> en la pestaña Inicio.</div>')
    return "".join(parts)


def results_html(rec: dict | None, found: dict[str, int] | None = None) -> str:
    if not rec:
        return '<div class="card">Aún no hay resultados. ¡Juega una partida!</div>'
    found = found or {}
    animals = " ".join(f'{ANIMAL_CATALOG[k]["emoji"]}×{v}' for k, v in found.items()) or "—"
    kpis = [
        ("Animales encontrados", rec["animales_atrapados"]),
        ("Aciertos", rec["aciertos"]),
        ("Errores", rec["errores"]),
        ("Se escondieron", rec["tiempos_agotados"]),
        ("Precisión", f'{rec["precision_pct"]:.1f} %'),
        ("Reacción promedio", f'{rec["tiempo_reaccion_promedio_s"]:.2f} s'),
        ("Nivel alcanzado", rec["nivel_alcanzado"]),
        ("Racha máxima", rec["racha_maxima"]),
        ("Duración", f'{rec["duracion_s"]:.1f} s'),
        ("Detecciones válidas", rec["detecciones_validas"]),
    ]
    grid = "".join(f'<div class="kpi"><small>{k}</small><span>{v}</span></div>' for k, v in kpis)
    return (f'<div class="hero">{LOGO_SVG}<div><small>Sesión #{rec["id_sesion"]} · Puntuación final</small>'
            f'<p class="res-big">{rec["puntuacion"]}</p><div class="species">{animals}</div></div></div>'
            f'<div class="card grid" style="margin-top:12px;grid-template-columns:repeat(auto-fit,minmax(150px,1fr))">{grid}</div>')


def create_ui(h) -> gr.Blocks:
    """Construye la interfaz. `h` es el módulo/objeto con los manejadores (app.py)."""
    with gr.Blocks(title="Busca el animalito", delete_cache=(60, 120)) as demo:
        # delete_callback libera el MediaPipe del jugador al cerrar la pestaña.
        session = gr.State(None, delete_callback=h.close_session)
        with gr.Tabs(selected="inicio") as tabs:
            with gr.Tab("🏠 Inicio", id="inicio"):
                gr.HTML(home_html())
                start_btn = gr.Button("🐾 Comenzar", variant="primary", size="lg")

            with gr.Tab("🎮 Jugar", id="jugar"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3):
                        # El área de juego se envía como <img> en base64 dentro de HTML:
                        # así el fotograma viaja en memoria y Gradio NUNCA lo escribe
                        # en su caché de disco (gr.Image sí guarda cada salida como archivo).
                        stage = gr.HTML(stage_html(None), label="Área de juego")
                    with gr.Column(scale=2, min_width=300):
                        cam = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                                       label="Tu cámara (pulsa ● para empezar)", height=200,
                                       webcam_options=gr.WebcamOptions(
                                           mirror=True, constraints=config.CAMERA_CONSTRAINTS))
                        hud = gr.HTML(hud_html(h.empty_view()))
                        with gr.Row():
                            recal_btn = gr.Button("🎯 Recalibrar")
                            new_btn = gr.Button("🔄 Nueva partida")
                        with gr.Row():
                            undo_btn = gr.Button("↩️ Deshacer último error")
                            stop_btn = gr.Button("⏹️ Terminar", variant="stop")
                        feedback = gr.Markdown()

            with gr.Tab("🏆 Resultados", id="resultados"):
                results = gr.HTML(results_html(None))
                again_btn = gr.Button("🐾 Volver a jugar", variant="primary")
                gr.Markdown("### Historial de sesiones (solo datos numéricos)")
                table = gr.Dataframe(value=h.history_df(), interactive=False, wrap=True)
                with gr.Row():
                    json_btn = gr.Button("⬇️ Exportar JSON")
                    csv_btn = gr.Button("⬇️ Exportar CSV")
                files = gr.File(label="Archivos exportados", file_count="multiple")

        cam.stream(h.on_frame, inputs=[cam, session],
                   outputs=[stage, hud, results, table, tabs, session],
                   stream_every=config.STREAM_EVERY_S, time_limit=config.STREAM_TIME_LIMIT_S,
                   concurrency_limit=None, show_progress="hidden")
        start_btn.click(h.on_start, [session], [tabs, hud, feedback, session])
        recal_btn.click(h.on_recalibrate, [session], [hud, feedback, session])
        new_btn.click(h.on_new_game, [session], [hud, feedback, session])
        again_btn.click(h.on_play_again, [session], [tabs, hud, feedback, session])
        stop_btn.click(h.on_stop, [session], [hud, feedback, session])
        undo_btn.click(h.on_undo, [session], [hud, feedback, session])
        json_btn.click(h.on_export_json, None, [files])
        csv_btn.click(h.on_export_csv, None, [files])
    return demo
