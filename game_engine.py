"""
game_engine.py — Reglas y mecánicas de «Busca el animalito».

El motor NO dibuja ni conoce Gradio. Recibe, en cada fotograma, el instante
actual y las manos detectadas; actualiza el estado y lo expone para que
render.py e interface.py lo muestren. Esto permite probarlo de forma aislada.

Estructuras de datos que usa (y para qué):
  list   → self.events (secuencia temporal de eventos), self.reaction_times,
           AnimalManager.active (animales en pantalla), self.effects.
  dict   → self.stats (estadísticas), SCORING / DIFFICULTY_LEVELS (config),
           self.found_by_species, self.dwell, self.contact_lock.
  deque  → self.recent (últimos eventos para el HUD), y en tracking/calibración.
  pila   → self.op_stack (list con append/pop): historial de operaciones con
           «deshacer último error» (LIFO: solo se deshace la ÚLTIMA operación).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

import config
from animals import ANIMAL_CATALOG, Animal, AnimalManager
from calibration import CalibrationProfile, CalibrationStatus, Calibrator
from tracking import HandTracker
from vision import HandObservation


class Phase(str, Enum):
    INICIO = "inicio"
    CALIBRACION = "calibracion"
    CUENTA = "cuenta_regresiva"
    JUGANDO = "jugando"
    FIN = "fin"


@dataclass
class Effect:
    kind: str      # acierto | error | nivel | tiempo
    x: float
    y: float
    t: float       # instante real (para animar)
    text: str


def _new_stats() -> dict[str, int]:
    return {
        "puntuacion": 0,
        "objetivos_presentados": 0,
        "animales_atrapados": 0,
        "intentos": 0,
        "aciertos": 0,
        "errores": 0,
        "tiempos_agotados": 0,
        "racha": 0,
        "racha_maxima": 0,
        "nivel": 1,
        "detecciones_validas": 0,
        "fotogramas_procesados": 0,
        "fotogramas_con_manos": 0,
        "deshacer_usados": 0,
    }


class GameEngine:
    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.calibrator = Calibrator()
        self.tracker = HandTracker()
        self.animals = AnimalManager(self.rng)
        self.profile = CalibrationProfile.identity()
        self.calibrated = False
        self.phase = Phase.INICIO
        self.aspect = 4 / 3
        self.observations: list[HandObservation] = []
        self._reset_game_state()

    # ------------------------------------------------------------------ estado
    def _reset_game_state(self) -> None:
        self.stats = _new_stats()
        self.level = 1
        self.play_time = 0.0
        self.last_now: float | None = None
        self.paused = False
        self.events: list[tuple[float, str, int]] = []
        self.reaction_times: list[float] = []
        self.op_stack: list[dict] = []
        self.recent: deque[str] = deque(maxlen=config.HUD_EVENTS)
        self.effects: list[Effect] = []
        self.found_by_species: dict[str, int] = {}
        self.dwell: dict[tuple[str, int], int] = {}
        self.contact_lock: dict[str, tuple[float, float, float]] = {}
        self.last_event_t: dict[str, float] = {}
        self.undo_tokens = config.UNDO_TOKENS
        self.cursors: dict[str, tuple[float, float]] = {}
        self.calib_status: CalibrationStatus | None = None
        self.countdown_end: float | None = None
        self.finished_reason = ""
        self.final_metrics: dict | None = None
        self._finish_pending = False
        self.tracker.reset()
        self.tracker.valid_detections = 0
        self.animals.clear()

    @property
    def level_cfg(self) -> dict:
        return config.DIFFICULTY_LEVELS[self.level]

    @property
    def time_left(self) -> float:
        return max(0.0, config.GAME_DURATION_S - self.play_time)

    # --------------------------------------------------------------- comandos
    def start_calibration(self) -> None:
        """Pantalla de calibración (también sirve para recalibrar)."""
        self._reset_game_state()
        self.calibrator.reset()
        self.calibrated = False
        self.profile = CalibrationProfile.identity()
        self.phase = Phase.CALIBRACION

    def new_game(self) -> None:
        """Volver a jugar: si ya hay calibración se salta directo a la cuenta."""
        if not self.calibrated:
            self.start_calibration()
            return
        self._reset_game_state()
        self.phase = Phase.CUENTA
        self.countdown_end = None  # se fija con el primer fotograma

    def force_finish(self) -> None:
        if self.phase in (Phase.CUENTA, Phase.JUGANDO):
            self._finish("manual")

    def undo_last_error(self) -> tuple[bool, str]:
        """Comodín: deshace la última operación SOLO si fue un error (LIFO)."""
        if self.phase != Phase.JUGANDO:
            return False, "Solo puedes deshacer durante la partida."
        if self.undo_tokens <= 0:
            return False, "Ya usaste tu comodín en esta partida."
        if not self.op_stack or self.op_stack[-1]["tipo"] != "error":
            return False, "La última acción no fue un error."
        op = self.op_stack.pop()
        s = self.stats
        s["puntuacion"] -= op["puntos"]          # puntos era negativo → se devuelve
        s["errores"] -= 1
        s["intentos"] -= 1
        s["racha"] = op["racha_previa"]
        s["deshacer_usados"] += 1
        self.undo_tokens -= 1
        self.events.append((self.play_time, "deshacer", -op["puntos"]))
        self.recent.append(f"↩️ Error deshecho (+{-op['puntos']})")
        return True, "¡Error deshecho! Recuperaste tus puntos y tu racha."

    # --------------------------------------------------------- bucle principal
    def step(self, now: float, observations: list[HandObservation], aspect: float) -> None:
        """Procesa un fotograma. `now` = reloj monotónico en segundos."""
        dt = 0.0 if self.last_now is None else min(max(now - self.last_now, 0.0), config.MAX_DT_S)
        self.last_now = now
        self.aspect = aspect
        self.observations = observations
        self.stats["fotogramas_procesados"] += 1
        if observations:
            self.stats["fotogramas_con_manos"] += 1

        mapper = self.profile.to_game if self.calibrated else (lambda x, y: (x, y))
        self.cursors = self.tracker.update(now, observations, mapper)
        self.stats["detecciones_validas"] = self.tracker.valid_detections

        if self.phase == Phase.CALIBRACION:
            self.calib_status = self.calibrator.update(observations)
            if self.calib_status.done:
                self.profile = self.calib_status.profile
                self.calibrated = True
                self.tracker.reset()
                self.phase = Phase.CUENTA
                self.countdown_end = now + config.COUNTDOWN_S
        elif self.phase == Phase.CUENTA:
            if self.countdown_end is None:
                self.countdown_end = now + config.COUNTDOWN_S
            if now >= self.countdown_end:
                self.phase = Phase.JUGANDO
                self._new_round()
        elif self.phase == Phase.JUGANDO:
            self._play(now, dt)

        self.effects = [e for e in self.effects if now - e.t < config.EFFECT_DURATION_S]

    def _play(self, now: float, dt: float) -> None:
        # Degradación elegante: sin manos por un rato → pausa (el reloj se congela).
        self.paused = self.tracker.seconds_without_hands(now) > config.PAUSE_AFTER_LOST_S
        if self.paused:
            return
        self.play_time += dt
        self.animals.update(dt, self.aspect)

        target = self.animals.target
        if target is not None and target.remaining(self.play_time) <= 0:
            self._timeout(now, target)
        else:
            self._check_contacts(now)

        if self.phase == Phase.JUGANDO and self.play_time >= config.GAME_DURATION_S:
            self._finish("tiempo")

    # ------------------------------------------------------------ interacción
    def contact_radius(self, animal: Animal) -> float:
        """Radio de contacto = radio del animal + tolerancia relativa a la mano."""
        return animal.radius + self.profile.hand_scale * config.CAPTURE_TOLERANCE_HAND

    def _check_contacts(self, now: float) -> None:
        for key, (cx, cy) in self.cursors.items():
            lock = self.contact_lock.get(key)
            if lock is not None:
                lx, ly, lr = lock
                if math.hypot((cx - lx) * self.aspect, cy - ly) > lr * config.RELEASE_FACTOR:
                    del self.contact_lock[key]      # la mano salió: contacto liberado
                else:
                    continue                         # sigue en el mismo contacto: no duplicar
            if now - self.last_event_t.get(key, -1e9) < config.CAPTURE_COOLDOWN_S:
                continue
            for animal in list(self.animals.active):
                k = (key, animal.uid)
                r = self.contact_radius(animal)
                if animal.distance_to(cx, cy, self.aspect) <= r:
                    self.dwell[k] = self.dwell.get(k, 0) + 1
                    if self.dwell[k] >= config.DWELL_FRAMES:
                        self.dwell.pop(k, None)
                        self.contact_lock[key] = (animal.x, animal.y, r)
                        self.last_event_t[key] = now
                        if animal.is_target:
                            self._capture(animal, now)
                            return                   # cambió la ronda
                        self._wrong(animal, now)
                        break
                else:
                    self.dwell.pop(k, None)

    def _capture(self, animal: Animal, now: float) -> None:
        s = self.stats
        reaction = self.play_time - animal.born_t
        speed_bonus = round(config.SCORING["bono_velocidad_max"]
                            * animal.remaining(self.play_time) / animal.lifetime)
        streak_bonus = min(s["racha"] * config.SCORING["bono_racha"], config.SCORING["bono_racha_max"])
        points = config.SCORING["acierto"] + streak_bonus + speed_bonus

        self.op_stack.append({"tipo": "acierto", "puntos": points,
                              "racha_previa": s["racha"], "especie": animal.species})
        s["puntuacion"] += points
        s["aciertos"] += 1
        s["animales_atrapados"] += 1
        s["intentos"] += 1
        s["racha"] += 1
        s["racha_maxima"] = max(s["racha_maxima"], s["racha"])
        self.reaction_times.append(reaction)
        self.found_by_species[animal.species] = self.found_by_species.get(animal.species, 0) + 1
        self.events.append((self.play_time, "acierto", points))
        self.recent.append(f"{ANIMAL_CATALOG[animal.species]['emoji']} ¡{animal.name} atrapado! +{points}")
        self.effects.append(Effect("acierto", animal.x, animal.y, now, f"+{points}"))

        if s["aciertos"] % config.CAPTURES_PER_LEVEL == 0 and self.level < config.MAX_LEVEL:
            self.level += 1
            s["nivel"] = self.level
            self.events.append((self.play_time, "subir_nivel", 0))
            self.recent.append(f"⭐ ¡Nivel {self.level}: {self.level_cfg['nombre']}!")
            self.effects.append(Effect("nivel", 0.5, 0.5, now, f"¡Nivel {self.level}!"))

        if s["animales_atrapados"] >= config.GOAL_CAPTURES:
            self._finish("objetivo")
        else:
            self._new_round()

    def _wrong(self, animal: Animal, now: float) -> None:
        s = self.stats
        before = s["puntuacion"]
        s["puntuacion"] = max(0, before + config.SCORING["error"])
        delta = s["puntuacion"] - before
        self.op_stack.append({"tipo": "error", "puntos": delta,
                              "racha_previa": s["racha"], "especie": animal.species})
        s["errores"] += 1
        s["intentos"] += 1
        s["racha"] = 0
        self.events.append((self.play_time, "error", delta))
        self.recent.append(f"❌ Ese era un {animal.name} ({delta})")
        self.effects.append(Effect("error", animal.x, animal.y, now, "¡Ups!"))

    def _timeout(self, now: float, target: Animal) -> None:
        self.op_stack.append({"tipo": "tiempo_agotado", "puntos": 0,
                              "racha_previa": self.stats["racha"], "especie": target.species})
        self.stats["tiempos_agotados"] += 1
        self.stats["racha"] = 0
        self.events.append((self.play_time, "tiempo_agotado", 0))
        self.recent.append(f"⌛ El {target.name} se escondió")
        self.effects.append(Effect("tiempo", target.x, target.y, now, "¡Se fue!"))
        self._new_round()

    def _new_round(self) -> None:
        self.dwell.clear()
        self.animals.spawn_round(self.play_time, self.level_cfg,
                                 list(self.cursors.values()), self.aspect)
        self.stats["objetivos_presentados"] += 1

    def _finish(self, reason: str) -> None:
        self.phase = Phase.FIN
        self.finished_reason = reason
        self.animals.clear()
        self.final_metrics = self.metrics()
        self._finish_pending = True

    def consume_finished(self) -> dict | None:
        """Devuelve las métricas finales UNA sola vez (para guardarlas)."""
        if self._finish_pending:
            self._finish_pending = False
            return self.final_metrics
        return None

    # ---------------------------------------------------------------- métricas
    def metrics(self) -> dict[str, float | int]:
        """Métricas numéricas de la sesión. Toda división está protegida."""
        s = self.stats
        intentos = s["intentos"]
        frames = s["fotogramas_procesados"]
        return {
            "duracion_s": round(self.play_time, 2),
            "puntuacion": int(s["puntuacion"]),
            "objetivos_presentados": int(s["objetivos_presentados"]),
            "animales_atrapados": int(s["animales_atrapados"]),
            "intentos": int(intentos),
            "aciertos": int(s["aciertos"]),
            "errores": int(s["errores"]),
            "tiempos_agotados": int(s["tiempos_agotados"]),
            "precision_pct": round(100.0 * s["aciertos"] / intentos, 2) if intentos else 0.0,
            "tiempo_reaccion_promedio_s": round(float(np.mean(self.reaction_times)), 3)
            if self.reaction_times else 0.0,
            "nivel_alcanzado": int(self.level),
            "racha_maxima": int(s["racha_maxima"]),
            "detecciones_validas": int(s["detecciones_validas"]),
            "fotogramas_procesados": int(frames),
            "tasa_deteccion_pct": round(100.0 * s["fotogramas_con_manos"] / frames, 2) if frames else 0.0,
            "deshacer_usados": int(s["deshacer_usados"]),
        }
