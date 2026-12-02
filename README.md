# 🐾 Busca el animalito

Videojuego educativo controlado con las manos mediante **MediaPipe Hands** (HandLandmarker), con interfaz web en **Gradio**.
Proyecto del tercer parcial · Estructura de Datos – TSI503 · Universitaria Tecnológica de Santander.

## Ejecución rápida (Google Colab — recomendado)
1. Sube `Busca_el_animalito.ipynb` a Colab (Archivo → Subir cuaderno).
2. `Entorno de ejecución → Ejecutar todas`.
3. En la celda 8 aparece `Running on public URL: https://xxxx.gradio.live`: ábrelo, permite la cámara y juega.

## Ejecución local (opcional)
```bash
pip install -r requirements.txt
python -m pytest -v tests/        # pruebas automáticas
python app.py --share             # servidor local + enlace público
```
La primera ejecución descarga el modelo oficial `models/hand_landmarker.task`.

## Estructura
| Archivo | Responsabilidad |
|---|---|
| `config.py` | Constantes y umbrales configurables (dict de niveles y puntuación) |
| `vision.py` | Detección de manos con MediaPipe (21 landmarks, palma, escala) |
| `calibration.py` | Calibración inicial y normalización de coordenadas |
| `tracking.py` | Seguimiento por mano y suavizado con `deque` |
| `animals.py` | Catálogo de animales, sprites y administración de objetivos |
| `game_engine.py` | Reglas: capturas, errores, rachas, niveles, temporizador, pila de deshacer |
| `data_manager.py` | Métricas, DataFrame, JSON/CSV y validación |
| `render.py` | Dibujo del área de juego (separado de la lógica) |
| `interface.py` | Pantallas y estilos de Gradio |
| `app.py` | Integración y publicación |
| `tests/test_juego.py` | 27 pruebas automáticas (pytest) |
| `ejemplos/` | JSON y CSV de ejemplo generados por el motor real en partidas automáticas |

## Rendimiento
La webcam se pide a 480×360 (Gradio pide 1920×1440 por defecto), MediaPipe trabaja en modo VIDEO con un detector por jugador
y el panel lateral se reenvía solo cuando cambia: unos 75 KB por fotograma y ≈11 ms de cómputo.

## Privacidad
No se guardan fotos, videos ni landmarks. Los fotogramas se procesan en memoria; el área de juego se envía al navegador
como imagen en base64 dentro de HTML, de modo que Gradio no la escribe en disco. Solo se guardan números en `resultados/sesiones.json`.
