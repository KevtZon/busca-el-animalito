"""
config.py — Constantes y parámetros configurables de «Busca el animalito».

Todos los umbrales del proyecto viven aquí para poder ajustarlos sin tocar la
lógica. Cada constante explica qué controla y por qué tiene ese valor.

Sistema de coordenadas usado en todo el proyecto
------------------------------------------------
* X e Y están normalizadas en [0, 1] respecto al ancho y alto del fotograma
  (así lo entrega MediaPipe), por lo que funcionan con cualquier resolución.
* Las DISTANCIAS se miden en «unidades de alto»: dx se multiplica por la
  relación de aspecto (ancho/alto) para que un círculo sea un círculo y no un
  óvalo. Nunca usamos píxeles absolutos como criterio de interacción.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
# Modelo oficial de Google para la tarea HandLandmarker (MediaPipe Tasks).
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
RESULTS_DIR = BASE_DIR / "resultados"
RESULTS_JSON = RESULTS_DIR / "sesiones.json"
RESULTS_CSV = RESULTS_DIR / "sesiones.csv"

# ---------------------------------------------------------------------------
# Visión artificial (MediaPipe Hands / HandLandmarker)
# ---------------------------------------------------------------------------
MAX_HANDS = 2                     # el juego acepta una o dos manos
MIN_DETECTION_CONFIDENCE = 0.5    # valor por defecto recomendado por MediaPipe
MIN_PRESENCE_CONFIDENCE = 0.5
# Todo el pipeline trabaja a 480 px de ancho: MediaPipe redimensiona
# internamente a 192–224 px, así que más resolución no mejora la detección y
# solo hace más lento el envío de cada fotograma por el túnel de Gradio.
PROCESS_WIDTH = 480
# Modo VIDEO: MediaPipe SIGUE la mano entre fotogramas y solo vuelve a ejecutar
# el detector de palmas cuando la pierde (más rápido que IMAGE, que busca la
# mano desde cero en cada fotograma). Cada jugador tiene su propia instancia.
RUNNING_MODE = "VIDEO"
# Puntos usados para el «centro de la palma»: muñeca (0) y las bases de los
# dedos índice, medio, anular y meñique (5, 9, 13, 17). Son los puntos más
# estables: no cambian aunque el jugador doble los dedos.
PALM_LANDMARKS = (0, 5, 9, 13, 17)
# Escala de la mano = distancia muñeca(0) → base del dedo medio(9).
HAND_SCALE_LANDMARKS = (0, 9)
WRIST, MIDDLE_MCP = HAND_SCALE_LANDMARKS

# ---------------------------------------------------------------------------
# Seguimiento y suavizado (tracking.py)
# ---------------------------------------------------------------------------
SMOOTHING_WINDOW = 5         # tamaño del deque de posiciones (≈0,5 s a 10 fps)
SMOOTHING_MAX_AGE_S = 0.6    # se descartan posiciones más viejas que esto
LOST_GRACE_S = 0.4           # tolerancia a pérdidas breves (un parpadeo)
PAUSE_AFTER_LOST_S = 1.2     # sin manos más de 1,2 s → el juego se pausa

# ---------------------------------------------------------------------------
# Calibración (calibration.py)
# ---------------------------------------------------------------------------
CALIB_REQUIRED_FRAMES = 12          # ≈1,2 s de mano estable a 10 fps
CALIB_ZONE = (0.25, 0.15, 0.75, 0.85)  # recuadro guía (x1, y1, x2, y2)
CALIB_FRAME_MARGIN = 0.01           # todos los landmarks deben verse completos
CALIB_MIN_HAND_SCALE = 0.07         # más pequeña = jugador demasiado lejos
CALIB_MAX_HAND_SCALE = 0.45         # más grande = demasiado cerca
# Inestabilidad máxima: desplazamiento medio respecto al centroide, medido en
# «tamaños de mano». 0,15 permite el temblor natural pero no un movimiento.
CALIB_MAX_JITTER = 0.15
# Escala típica de una mano con el brazo semiextendido frente a una webcam.
REFERENCE_HAND_SCALE = 0.20
# Ganancia: amplifica el movimiento para que no haya que estirarse hasta el
# borde. Si el jugador está lejos (mano pequeña) la ganancia sube.
BASE_GAIN = 1.25
GAIN_LIMITS = (1.0, 1.9)
PLAY_MARGIN = 0.04                  # el cursor nunca toca el borde exacto

# ---------------------------------------------------------------------------
# Interacción y capturas (game_engine.py)
# ---------------------------------------------------------------------------
# Tolerancia extra del área de contacto, relativa al tamaño de la mano: una
# mano grande (cercana) tiene un área de contacto proporcionalmente mayor.
CAPTURE_TOLERANCE_HAND = 0.35
DWELL_FRAMES = 2            # fotogramas seguidos dentro del objetivo para capturar
RELEASE_FACTOR = 1.3        # hay que salir 1,3× del radio para «soltar» el contacto
CAPTURE_COOLDOWN_S = 0.5    # tiempo mínimo entre dos eventos de la misma mano
MIN_SPAWN_DISTANCE = 0.30   # distancia mínima entre un animal nuevo y las manos
MIN_ANIMAL_SEPARATION = 0.22

# ---------------------------------------------------------------------------
# Reglas de la partida
# ---------------------------------------------------------------------------
GAME_DURATION_S = 60        # duración de la partida (tiempo de juego real)
COUNTDOWN_S = 3             # cuenta regresiva tras calibrar
GOAL_CAPTURES = 20          # la partida también termina al atrapar 20 animales
CAPTURES_PER_LEVEL = 4      # cada 4 capturas se sube de nivel
UNDO_TOKENS = 1             # comodines «deshacer último error» por partida

# Diccionario de puntuación.
SCORING = {
    "acierto": 100,
    "bono_racha": 20,          # por cada acierto consecutivo previo
    "bono_racha_max": 100,
    "bono_velocidad_max": 50,  # si se atrapa al instante
    "error": -30,              # tocar un animal que no es el objetivo
}

# Diccionario de niveles de dificultad. El radio está en unidades de alto,
# la velocidad en unidades de alto por segundo.
DIFFICULTY_LEVELS = {
    1: {"nombre": "Explorador", "radio": 0.110, "velocidad": 0.00, "vida_s": 8.0, "distractores": 1},
    2: {"nombre": "Rastreador", "radio": 0.100, "velocidad": 0.06, "vida_s": 7.0, "distractores": 2},
    3: {"nombre": "Guardabosques", "radio": 0.090, "velocidad": 0.10, "vida_s": 6.0, "distractores": 2},
    4: {"nombre": "Naturalista", "radio": 0.080, "velocidad": 0.14, "vida_s": 5.0, "distractores": 3},
    5: {"nombre": "Maestro animal", "radio": 0.070, "velocidad": 0.18, "vida_s": 4.5, "distractores": 4},
}
MAX_LEVEL = max(DIFFICULTY_LEVELS)

# ---------------------------------------------------------------------------
# Rendimiento e interfaz
# ---------------------------------------------------------------------------
STREAM_EVERY_S = 0.10        # Gradio envía un fotograma cada 100 ms (≈10 fps)
# Resolución que se pide a la webcam. Sin esto Gradio pide 1920×1440 y cada
# fotograma pesa ~10 veces más: era la causa principal de que la cámara se trabara.
CAMERA_CONSTRAINTS = {"video": {"width": {"ideal": 480}, "height": {"ideal": 360},
                                "frameRate": {"ideal": 15, "max": 20}}}
OUTPUT_JPEG_QUALITY = 70     # calidad del área de juego enviada al navegador
HUD_MIN_INTERVAL_S = 0.30    # el panel lateral se reenvía como máximo ~3 veces/s
STREAM_TIME_LIMIT_S = 600    # cada flujo de cámara dura máx. 10 min
MAX_DT_S = 0.5               # si llega un fotograma tarde, no «saltamos» el juego
EFFECT_DURATION_S = 0.7
HUD_EVENTS = 5               # eventos recientes visibles
