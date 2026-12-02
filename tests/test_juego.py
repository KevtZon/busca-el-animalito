"""
Pruebas funcionales de «Busca el animalito» (pytest).

Dos tipos de prueba, claramente separados:
  [MP]  usan el MediaPipe real (modelo .task) con imágenes reales.
  [LOG] prueban la lógica que va DESPUÉS de la detección (seguimiento,
        calibración, reglas, datos). Para ellas se construyen observaciones
        de mano con geometría conocida. NO es una simulación dentro del
        juego: el juego en ejecución solo recibe detecciones reales de
        MediaPipe; esto es una prueba unitaria aislada, como exige la
        ingeniería de software.

Las pruebas que requieren una mano real frente a la cámara (detección de
una y dos manos con MediaPipe) están en la celda «Pruebas con cámara» del
cuaderno de Colab, porque necesitan a una persona.

Ejecutar:  python -m pytest -v tests/
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from calibration import CalibrationProfile, Calibrator  # noqa: E402
from data_manager import DataManager, DataValidationError, validate_record  # noqa: E402
from game_engine import GameEngine, Phase  # noqa: E402
from tracking import HandTracker, SmoothedPoint  # noqa: E402
from vision import HandObservation  # noqa: E402

ASPECT = 4 / 3

# Forma aproximada de una mano abierta, en «tamaños de mano» (muñeca→MCP medio = 1).
_TEMPLATE = np.array([
    [0.00, 0.50], [-0.35, 0.35], [-0.55, 0.15], [-0.70, -0.05], [-0.85, -0.20],   # muñeca, pulgar
    [-0.30, -0.45], [-0.35, -0.80], [-0.38, -1.00], [-0.40, -1.15],               # índice
    [0.00, -0.50], [0.00, -0.88], [0.00, -1.10], [0.00, -1.28],                   # medio
    [0.25, -0.45], [0.28, -0.80], [0.30, -1.00], [0.31, -1.15],                   # anular
    [0.45, -0.35], [0.52, -0.62], [0.56, -0.78], [0.58, -0.92],                   # meñique
])


def make_hand(cx, cy, scale=0.2, label="Right", aspect=ASPECT):
    """Observación cuya palma queda exactamente en (cx, cy) y escala = scale."""
    pts = _TEMPLATE * scale
    pts[:, 0] /= aspect
    palm = pts[list(config.PALM_LANDMARKS)].mean(axis=0)
    pts = pts - palm + np.array([cx, cy])
    lm = np.c_[pts, np.zeros(21)].astype(np.float32)
    return HandObservation(lm, label, 0.95, aspect)


def calibrated_engine(seed=1):
    e = GameEngine(seed=seed)
    e.start_calibration()
    t = 100.0
    for _ in range(config.CALIB_REQUIRED_FRAMES):
        e.step(t, [make_hand(0.5, 0.5)], ASPECT)
        t += 0.1
    assert e.phase == Phase.CUENTA
    t = e.countdown_end + 0.01
    e.step(t, [make_hand(0.5, 0.5)], ASPECT)
    assert e.phase == Phase.JUGANDO
    return e, t


def game_to_camera(e, gx, gy):
    """Inverso de CalibrationProfile.to_game (para poner la mano sobre un animal)."""
    p = e.profile
    return p.neutral_x + (gx - 0.5) / p.gain, p.neutral_y + (gy - 0.5) / p.gain


def hold_on(e, t, gx, gy, frames, dt=0.1):
    x, y = game_to_camera(e, gx, gy)
    for _ in range(frames):
        t += dt
        e.step(t, [make_hand(x, y)], ASPECT)
    return t


# ---------------------------------------------------------------- MediaPipe real
@pytest.fixture(scope="module")
def detector():
    from vision import MediaPipeHandDetector
    if not config.MODEL_PATH.exists():
        pytest.skip("Modelo hand_landmarker.task no disponible")
    d = MediaPipeHandDetector(config.MODEL_PATH)
    yield d
    d.close()


def test_mp_modelo_carga_y_sin_manos(detector):
    """[MP] Prueba 3: ausencia de manos (imagen sin personas)."""
    blank = np.full((480, 640, 3), 200, np.uint8)
    noise = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    assert detector.detect(blank) == []
    assert detector.detect(noise) == []      # también reescala 1280→640


def test_mp_modo_video_seguimiento():
    """[MP] Modo VIDEO (el del juego): marcas de tiempo repetidas o que
    retroceden no rompen MediaPipe; sin manos devuelve 0."""
    from vision import MediaPipeHandDetector
    if not config.MODEL_PATH.exists():
        pytest.skip("Modelo no disponible")
    d = MediaPipeHandDetector(config.MODEL_PATH, running_mode="VIDEO")
    frame = np.full((360, 480, 3), 190, np.uint8)
    try:
        for ts in (10.0, 10.0, 9.5, 10.1, 10.2):
            assert d.detect(frame, ts) == []
    finally:
        d.close()


def test_mp_entrada_invalida(detector):
    """[MP] Fotograma vacío o en escala de grises no rompe el detector."""
    assert detector.detect(None) == []
    assert detector.detect(np.zeros((10, 10), np.uint8)) == []


# ---------------------------------------------------------------- detección/tracking
def test_log_una_mano():
    """[LOG] Prueba 1: una mano → un cursor en la posición de la palma."""
    tr = HandTracker()
    cur = tr.update(1.0, [make_hand(0.3, 0.6)], lambda x, y: (x, y))
    assert list(cur) == ["Right"]
    assert cur["Right"] == pytest.approx((0.3, 0.6), abs=1e-4)


def test_log_dos_manos_y_etiquetas_repetidas():
    """[LOG] Prueba 2: dos manos → dos cursores; si MediaPipe repite la etiqueta,
    se separan por posición X."""
    tr = HandTracker()
    cur = tr.update(1.0, [make_hand(0.3, 0.5, label="Left"), make_hand(0.7, 0.5)], lambda x, y: (x, y))
    assert set(cur) == {"Left", "Right"}
    tr2 = HandTracker()
    cur2 = tr2.update(1.0, [make_hand(0.8, 0.5), make_hand(0.2, 0.5)], lambda x, y: (x, y))
    assert cur2["Left"][0] < cur2["Right"][0]


def test_log_escala_y_distancias_independientes_de_resolucion():
    h1 = make_hand(0.5, 0.5, scale=0.2, aspect=4 / 3)
    h2 = make_hand(0.5, 0.5, scale=0.2, aspect=16 / 9)
    assert h1.scale == pytest.approx(0.2, abs=1e-4)
    assert h2.scale == pytest.approx(0.2, abs=1e-4)
    assert h1.palm == pytest.approx((0.5, 0.5), abs=1e-4)


def test_log_perdida_temporal():
    """[LOG] Prueba 4: pérdida breve se tolera; pérdida larga borra datos viejos."""
    tr = HandTracker()
    ident = lambda x, y: (x, y)  # noqa: E731
    tr.update(1.0, [make_hand(0.4, 0.4)], ident)
    assert "Right" in tr.update(1.0 + config.LOST_GRACE_S * 0.5, [], ident)
    assert tr.update(1.0 + config.LOST_GRACE_S + 0.05, [], ident) == {}
    assert len(tr.tracks) == 0


def test_log_pausa_por_perdida_congela_tiempo():
    e, t = calibrated_engine()
    t = hold_on(e, t, 0.5, 0.5, 3)
    before = e.play_time
    for _ in range(30):                     # 3 s sin manos
        t += 0.1
        e.step(t, [], ASPECT)
    assert e.paused
    assert e.play_time - before < config.PAUSE_AFTER_LOST_S + 0.2
    t = hold_on(e, t, 0.5, 0.5, 2)
    assert not e.paused


def test_log_suavizado_y_cambio_de_posicion():
    """[LOG] Prueba 6: el cursor sigue el cambio de posición sin saltos bruscos."""
    sp = SmoothedPoint(window=5)
    for i in range(5):
        sp.add(i * 0.1, 0.2, 0.5)
    sp.add(0.5, 0.8, 0.5)                   # salto brusco
    x, _ = sp.value(0.5)
    assert 0.2 < x < 0.8                    # amortiguado
    for i in range(6, 12):
        sp.add(i * 0.1, 0.8, 0.5)
    assert sp.value(1.1)[0] == pytest.approx(0.8)
    assert sp.value(5.0) is None            # datos demasiado antiguos se ignoran


# ---------------------------------------------------------------- calibración
def test_log_calibracion_correcta():
    """[LOG] Prueba 5: mano estable en el recuadro → perfil calibrado."""
    c = Calibrator()
    st = None
    for i in range(config.CALIB_REQUIRED_FRAMES):
        st = c.update([make_hand(0.52 + 0.002 * (i % 2), 0.48, scale=0.12)])
    assert st.done
    p = st.profile
    assert p.neutral_x == pytest.approx(0.521, abs=0.01)
    assert p.hand_scale == pytest.approx(0.12, abs=1e-3)
    assert p.gain > config.BASE_GAIN        # mano pequeña (lejos) → más ganancia
    assert p.to_game(p.neutral_x, p.neutral_y) == pytest.approx((0.5, 0.5))


@pytest.mark.parametrize("hand,code", [
    (None, "sin_mano"),
    (make_hand(0.1, 0.5), "fuera"),
    (make_hand(0.5, 0.5, scale=0.03), "lejos"),
    (make_hand(0.5, 0.5, scale=0.6), "cerca"),
    (make_hand(0.8, 0.5, scale=0.1), "zona"),
])
def test_log_calibracion_mensajes_de_correccion(hand, code):
    st = Calibrator().update([] if hand is None else [hand])
    assert st.code == code and not st.done and st.message


def test_log_calibracion_rechaza_mano_inestable():
    c = Calibrator()
    for i in range(config.CALIB_REQUIRED_FRAMES * 2):
        st = c.update([make_hand(0.4 + 0.2 * (i % 2), 0.5)])
    assert not st.done and st.code == "quieta"


# ---------------------------------------------------------------- reglas del juego
def test_log_captura_y_puntuacion():
    """[LOG] Pruebas 7 y 9: capturar el objetivo suma puntos y estadísticas."""
    e, t = calibrated_engine()
    tgt = e.animals.target
    hold_on(e, t, tgt.x, tgt.y, config.DWELL_FRAMES)
    s = e.stats
    assert s["aciertos"] == 1 and s["animales_atrapados"] == 1 and s["intentos"] == 1
    assert s["puntuacion"] >= config.SCORING["acierto"]
    assert e.reaction_times and e.op_stack[-1]["tipo"] == "acierto"
    assert e.animals.target is not tgt      # nueva ronda


def test_log_sin_captura_con_un_solo_fotograma():
    e, t = calibrated_engine()
    tgt = e.animals.target
    hold_on(e, t, tgt.x, tgt.y, 1)          # pasar «de rozón» no cuenta
    assert e.stats["aciertos"] == 0


def test_log_prevencion_de_duplicados():
    """[LOG] Prueba 8: quedarse sobre un animal equivocado cuenta UN solo error."""
    e, t = calibrated_engine()
    wrong = next(a for a in e.animals.active if not a.is_target)
    wrong.vx = wrong.vy = 0
    e.animals.target.lifetime = 999
    hold_on(e, t, wrong.x, wrong.y, 20)
    assert e.stats["errores"] == 1
    assert e.stats["puntuacion"] == 0       # nunca negativa


def test_log_pila_deshacer_ultimo_error():
    e, t = calibrated_engine()
    tgt = e.animals.target
    t = hold_on(e, t, tgt.x, tgt.y, config.DWELL_FRAMES)
    pts = e.stats["puntuacion"]
    wrong = next(a for a in e.animals.active if not a.is_target)
    wrong.vx = wrong.vy = 0
    t = hold_on(e, t, 0.5, 0.5, 6)          # espera el enfriamiento entre eventos
    hold_on(e, t, wrong.x, wrong.y, config.DWELL_FRAMES)
    assert e.stats["puntuacion"] == pts + config.SCORING["error"]
    ok, _ = e.undo_last_error()
    assert ok and e.stats["puntuacion"] == pts and e.stats["errores"] == 0
    assert e.stats["racha"] == 1            # la racha se recupera
    ok2, _ = e.undo_last_error()
    assert not ok2                          # comodín agotado / tope no es error


def test_log_temporizador_y_fin_de_partida():
    """[LOG] Prueba 10: el juego termina al agotarse el tiempo."""
    e, t = calibrated_engine()
    for a in e.animals.active:
        a.x, a.y, a.vx, a.vy = 0.9, 0.9, 0, 0
    steps = int((config.GAME_DURATION_S + 1) / 0.1)
    hold_on(e, t, 0.1, 0.15, steps)
    assert e.phase == Phase.FIN and e.finished_reason == "tiempo"
    assert e.play_time == pytest.approx(config.GAME_DURATION_S, abs=0.11)
    assert e.stats["tiempos_agotados"] >= 1
    m = e.consume_finished()
    assert m is not None and e.consume_finished() is None   # se guarda una vez


def test_log_cambio_de_dificultad():
    """[LOG] Prueba 11: cada CAPTURES_PER_LEVEL capturas sube el nivel."""
    e, t = calibrated_engine()
    r1 = e.animals.target.radius
    for _ in range(config.CAPTURES_PER_LEVEL):
        tgt = e.animals.target
        tgt.vx = tgt.vy = 0
        t = hold_on(e, t, tgt.x, tgt.y, config.DWELL_FRAMES)
        # se queda donde atrapó (los nuevos animales nacen lejos de la mano)
        t = hold_on(e, t, tgt.x, tgt.y, 6)
    assert e.level == 2
    assert e.animals.target.radius < r1
    assert e.level_cfg["velocidad"] > config.DIFFICULTY_LEVELS[1]["velocidad"]


def test_log_reinicio_de_partida():
    """[LOG] Prueba 14: nueva partida reinicia estadísticas y conserva la calibración."""
    e, t = calibrated_engine()
    tgt = e.animals.target
    hold_on(e, t, tgt.x, tgt.y, config.DWELL_FRAMES)
    prof = e.profile
    e.new_game()
    assert e.phase == Phase.CUENTA and e.stats["aciertos"] == 0 and e.op_stack == []
    assert e.profile == prof
    e.start_calibration()
    assert e.phase == Phase.CALIBRACION and not e.calibrated


# ---------------------------------------------------------------- datos
def _metrics_of_short_game():
    e, t = calibrated_engine()
    tgt = e.animals.target
    t = hold_on(e, t, tgt.x, tgt.y, config.DWELL_FRAMES)
    e.force_finish()
    return e.consume_finished()


def test_log_metricas_sin_division_entre_cero():
    e = GameEngine()
    m = e.metrics()
    assert m["precision_pct"] == 0.0 and m["tiempo_reaccion_promedio_s"] == 0.0


def test_log_dataframe_y_json(tmp_path):
    """[LOG] Pruebas 12 y 13: DataFrame y exportación/recarga JSON."""
    dm = DataManager(tmp_path / "s.json", tmp_path / "s.csv")
    r1 = dm.create_record(_metrics_of_short_game(), time.time())
    r2 = dm.create_record(_metrics_of_short_game(), time.time())
    assert (r1["id_sesion"], r2["id_sesion"]) == (1, 2)
    df = dm.dataframe()
    assert len(df) == 2 and all(np.issubdtype(t, np.number) for t in df.dtypes)
    data = json.loads(dm.export_json().read_text())
    assert len(data) == 2
    assert dm.export_csv().exists()
    assert len(DataManager(tmp_path / "s.json").records) == 2       # persiste
    dm.update_record(1, puntuacion=r1["puntuacion"] + 1)
    assert dm.get_session(1)["puntuacion"] == r1["puntuacion"] + 1


def test_log_privacidad_solo_numeros():
    rec = {"id_sesion": 1, **_metrics_of_short_game(), "marca_tiempo_unix": 1}
    validate_record(rec)
    for bad in ({"foto": "data:image/jpeg;base64,..."}, {"puntuacion": "100"},
                {"puntuacion": [1, 2]}, {"precision_pct": 140.0}, {"errores": -1}):
        with pytest.raises(DataValidationError):
            validate_record({**rec, **bad})


# ---------------------------------------------------------------- integración
def test_integracion_gradio_y_pipeline(detector, tmp_path, monkeypatch):
    """[MP] Prueba 15: la app Gradio se construye, sirve HTTP y procesa un
    fotograma real de extremo a extremo (MediaPipe + motor + render)."""
    import urllib.request

    import app
    import vision
    monkeypatch.setattr(vision, "_shared", detector)
    monkeypatch.setattr(app, "DATA", DataManager(tmp_path / "s.json"))

    s = app.GameSession()
    s.engine.start_calibration()
    frame = np.full((720, 1280, 3), 180, np.uint8)      # se reduce a 480 px de ancho
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        out = s.process(frame)
        times.append(time.perf_counter() - t0)
    assert out.shape == (270, 480, 3) and out.dtype == np.uint8
    assert s.detector is not None and s.detector.video            # modo VIDEO por jugador
    assert s.engine.calib_status.code == "sin_mano"
    print(f"\n   tiempo medio por fotograma (detección+lógica+render): {1000 * np.mean(times[2:]):.1f} ms")

    res = app.on_frame(frame, s)
    assert len(res) == 6 and res[0].startswith('<div class="stage"><img')
    demo = app.build()
    demo.queue()
    demo.launch(prevent_thread_lock=True, server_port=7861, quiet=True)
    try:
        with urllib.request.urlopen("http://127.0.0.1:7861/config", timeout=10) as r:
            cfg = json.loads(r.read())
        stream = [d for d in cfg["dependencies"] if any(t[1] == "stream" for t in d["targets"])]
        assert stream, "no se registró el evento stream de la cámara"
        assert stream[0]["stream_every"] == config.STREAM_EVERY_S
    finally:
        demo.close()

    # Evento «stream» procesado por el propio pipeline de Gradio (pre/post-
    # proceso reales), con el fotograma en base64 como lo envía el navegador.
    import asyncio
    import base64
    import io

    from PIL import Image
    from gradio.state_holder import SessionState
    fn = next(f for f in demo.fns.values() if any(t[1] == "stream" for t in f.targets))
    cache = Path(next(b for b in demo.blocks.values() if hasattr(b, "GRADIO_CACHE")).GRADIO_CACHE)
    before = set(cache.rglob("*")) if cache.exists() else set()
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, "JPEG")
    payload = {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
               "path": None, "meta": {"_type": "gradio.FileData"}}
    state = SessionState(demo)
    for _ in range(3):
        out = asyncio.run(demo.process_api(block_fn=fn, inputs=[payload, None], state=state))
    assert "data:image/jpeg;base64," in out["data"][0]
    sess = state[fn.inputs[1]._id]
    assert sess.engine.stats["fotogramas_procesados"] == 3      # el estado persiste
    sess.close()
    sess.engine.calibrated = True
    sess.engine.new_game()
    sess.engine.force_finish()
    out = asyncio.run(demo.process_api(block_fn=fn, inputs=[payload, None], state=state))
    assert out["data"][4]["selected"] == "resultados"             # salta a Resultados

    # Privacidad: ningún fotograma escrito en disco (ni en resultados ni en la caché de Gradio).
    after = set(cache.rglob("*")) if cache.exists() else set()
    img_ext = {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm"}
    assert not [p for p in after - before if p.suffix.lower() in img_ext]
    assert not [p for p in tmp_path.rglob("*") if p.suffix.lower() in img_ext]
