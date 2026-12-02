"""
data_manager.py — Métricas y persistencia (Pandas + JSON).

Privacidad: aquí SOLO entran números. `validate_record()` rechaza cualquier
valor que no sea int/float, de modo que es imposible guardar por error una
imagen, un fotograma, un nombre o landmarks de la mano.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import pandas as pd

import config

# Orden de columnas del DataFrame (todas numéricas).
COLUMNS = [
    "id_sesion", "duracion_s", "puntuacion", "objetivos_presentados",
    "animales_atrapados", "intentos", "aciertos", "errores", "tiempos_agotados",
    "precision_pct", "tiempo_reaccion_promedio_s", "nivel_alcanzado",
    "racha_maxima", "detecciones_validas", "fotogramas_procesados",
    "tasa_deteccion_pct", "deshacer_usados", "marca_tiempo_unix",
]


class DataValidationError(ValueError):
    pass


def validate_record(rec: dict) -> None:
    """Integridad: campos completos, solo números, valores coherentes."""
    missing = [c for c in COLUMNS if c not in rec]
    if missing:
        raise DataValidationError(f"Faltan campos: {missing}")
    extra = [k for k in rec if k not in COLUMNS]
    if extra:
        raise DataValidationError(f"Campos no permitidos: {extra}")
    for k, v in rec.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise DataValidationError(f"'{k}' debe ser numérico, llegó {type(v).__name__}")
        if isinstance(v, float) and not math.isfinite(v):
            raise DataValidationError(f"'{k}' no es un número finito")
        if v < 0:
            raise DataValidationError(f"'{k}' no puede ser negativo")
    if not 0 <= rec["precision_pct"] <= 100:
        raise DataValidationError("precision_pct fuera de [0, 100]")
    if rec["aciertos"] + rec["errores"] != rec["intentos"]:
        raise DataValidationError("aciertos + errores debe ser igual a intentos")
    if rec["animales_atrapados"] != rec["aciertos"]:
        raise DataValidationError("animales_atrapados debe coincidir con aciertos")
    if rec["aciertos"] > rec["objetivos_presentados"]:
        raise DataValidationError("no puede haber más aciertos que objetivos presentados")
    if not 1 <= rec["nivel_alcanzado"] <= config.MAX_LEVEL:
        raise DataValidationError("nivel_alcanzado fuera de rango")


class DataManager:
    """Registro de sesiones en memoria + archivo JSON (lista de objetos)."""

    def __init__(self, json_path: Path = config.RESULTS_JSON,
                 csv_path: Path = config.RESULTS_CSV) -> None:
        self.json_path = Path(json_path)
        self.csv_path = Path(csv_path)
        self._lock = threading.Lock()
        self.records: list[dict] = self._load()

    def _load(self) -> list[dict]:
        if not self.json_path.exists():
            return []
        try:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        valid = []
        for rec in data if isinstance(data, list) else []:
            try:
                validate_record(rec)
                valid.append(rec)
            except DataValidationError:
                continue  # un registro dañado no tumba la aplicación
        return valid

    def next_id(self) -> int:
        return max((int(r["id_sesion"]) for r in self.records), default=0) + 1

    def create_record(self, metrics: dict, timestamp: float) -> dict:
        """Crea, valida y guarda el registro de una sesión terminada."""
        with self._lock:
            rec = {"id_sesion": self.next_id(), **metrics, "marca_tiempo_unix": int(timestamp)}
            validate_record(rec)
            self.records.append(rec)
            self._write_json()
            return rec

    def update_record(self, session_id: int, **changes) -> dict:
        """Actualiza campos de una sesión existente (revalidando)."""
        with self._lock:
            for i, rec in enumerate(self.records):
                if rec["id_sesion"] == session_id:
                    new = {**rec, **changes}
                    validate_record(new)
                    self.records[i] = new
                    self._write_json()
                    return new
        raise KeyError(f"No existe la sesión {session_id}")

    def get_session(self, session_id: int) -> dict | None:
        return next((r for r in self.records if r["id_sesion"] == session_id), None)

    def dataframe(self) -> pd.DataFrame:
        if not self.records:
            return pd.DataFrame(columns=COLUMNS)
        return pd.DataFrame(self.records, columns=COLUMNS)

    def summary(self) -> dict:
        df = self.dataframe()
        if df.empty:
            return {"sesiones": 0}
        return {
            "sesiones": int(len(df)),
            "mejor_puntuacion": int(df["puntuacion"].max()),
            "precision_media_pct": round(float(df["precision_pct"].mean()), 2),
            "reaccion_media_s": round(float(df["tiempo_reaccion_promedio_s"].mean()), 3),
        }

    def _write_json(self) -> None:
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.json_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.records, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.json_path)   # escritura atómica: nunca queda un JSON a medias

    def export_json(self) -> Path:
        with self._lock:
            self._write_json()
        return self.json_path

    def export_csv(self) -> Path:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataframe().to_csv(self.csv_path, index=False)
        return self.csv_path
