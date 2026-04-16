"""
Lector de caracteres de placa usando modelo YOLO.

Soporta dos modos:
  1. Modelo local ONNX (recomendado): carga best.onnx + classes.txt
     - Usa cv2.dnn (sin dependencias extra)
     - Sin internet, sin limites de API
  2. API de Roboflow (fallback): requiere internet + API key

Uso:
  # Modelo local (recomendado despues de entrenar):
  python live_recognition.py --model best.onnx

  # API de Roboflow (requiere internet):
  python live_recognition.py --api-key tu_api_key
"""

import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request

import cv2
import numpy as np

# --- Estado global ---
_mode = None  # "local" or "api"
_available = False

# --- Modo local (ONNX via cv2.dnn) ---
_net = None
_classes = []
_input_size = 640

# --- Modo API (Roboflow) ---
_api_key = ""
_MODEL_ID = "alphanumeric-character-detection/1"
_API_URL = f"https://detect.roboflow.com/{_MODEL_ID}"


def _yolo_info(msg):
    if os.environ.get("LPR_QUIET"):
        return
    print(msg)


def _yolo_err(msg):
    print(msg, file=sys.stderr)


def _worth_logging_detection(text):
    """No spamear consola con ruido (CC, VV, lecturas cortas) alineado con utils._yolo_prefix_trustworthy."""
    if os.environ.get("YOLO_DEBUG"):
        return True
    if len(text) < 3:
        return False
    p = text[:3]
    if not all(c.isalpha() for c in p):
        return False
    if p[0] == p[1] == p[2]:
        return False
    if p[0] == p[1]:
        return False
    # Sin YOLO_DEBUG: solo 6 caracteres (placa completa) para no inundar con QGU20, AYP71, etc.
    if len(text) < 6:
        return False
    return True


_CLASS_MAP = {}
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    _CLASS_MAP[_c] = _c
    _CLASS_MAP[_c.lower()] = _c
for _d in "0123456789":
    _CLASS_MAP[_d] = _d
    _CLASS_MAP[f"-{_d}-"] = _d


def _normalize_class(class_name):
    """Convierte nombre de clase del modelo API a un solo caracter."""
    if class_name in _CLASS_MAP:
        return _CLASS_MAP[class_name]
    cleaned = re.sub(r"[^A-Za-z0-9]", "", class_name)
    if len(cleaned) == 1:
        return cleaned.upper()
    return None


def init(model_path=None, api_key=None):
    """Inicializa el lector YOLO.

    Intenta modelo local primero; si no esta disponible, usa la API.

    Args:
        model_path: ruta a archivo .onnx (ej: "best.onnx").
                    Busca classes.txt en la misma carpeta.
        api_key: API key de Roboflow (o variable de entorno ROBOFLOW_API_KEY).

    Returns:
        True si algun backend quedo disponible.
    """
    global _mode, _available, _net, _classes, _api_key

    # --- Intentar modelo local ---
    if model_path and os.path.isfile(model_path):
        try:
            _net = cv2.dnn.readNetFromONNX(model_path)

            classes_path = os.path.join(
                os.path.dirname(model_path) or ".", "classes.txt"
            )
            if os.path.isfile(classes_path):
                with open(classes_path, encoding="utf-8") as f:
                    _classes = [line.strip() for line in f if line.strip()]
            else:
                _classes = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
                _yolo_info("[YOLO] classes.txt no encontrado, usando orden por defecto.")

            _mode = "local"
            _available = True
            _yolo_info(f"[YOLO] Modelo local cargado: {model_path} ({len(_classes)} clases)")
            return True
        except Exception as e:
            _yolo_err(f"[YOLO] Error cargando modelo local: {e}")

    # --- Fallback: API de Roboflow ---
    if api_key is None:
        api_key = os.environ.get("ROBOFLOW_API_KEY", "")

    if api_key:
        _api_key = api_key
        _mode = "api"
        _available = True
        _yolo_info("[YOLO] API de Roboflow configurada correctamente.")
        return True

    return False


def is_available():
    """Indica si el lector YOLO esta disponible."""
    return _available


def read_chars(plate_img, confidence=None):
    """Detecta y lee caracteres de una imagen de placa.

    Args:
        plate_img: imagen recortada de la placa (numpy array, gray o BGR).
        confidence: umbral 0.0-1.0. Si es None: local 0.25, API 0.40.

    Returns:
        String con caracteres ordenados de izquierda a derecha.
    """
    if not _available:
        return ""

    if confidence is None:
        confidence = 0.25 if _mode == "local" else 0.40

    if _mode == "local":
        return _infer_local(plate_img, confidence)
    return _infer_api(plate_img, int(confidence * 100))


# ======================================================================
#  Inferencia local (ONNX via cv2.dnn)
# ======================================================================

def _infer_local(plate_img, confidence=0.25):
    """Ejecuta inferencia con el modelo ONNX local (vectorizado para RPi).

    Letterbox a 640x640 como en el entrenamiento Ultralytics (no usar 320->640).
    """
    if _net is None:
        return ""

    import time
    t0 = time.time()

    if len(plate_img.shape) == 2:
        plate_img = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR)

    h_orig, w_orig = plate_img.shape[:2]

    # Letterbox 640x640 igual que YOLO train/export (mantiene aspecto, relleno gris)
    scale = min(_input_size / h_orig, _input_size / w_orig)
    new_w, new_h = int(w_orig * scale), int(h_orig * scale)
    resized = cv2.resize(plate_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((_input_size, _input_size, 3), 114, dtype=np.uint8)
    canvas[:new_h, :new_w] = resized

    blob = cv2.dnn.blobFromImage(
        canvas, 1.0 / 255, (_input_size, _input_size), swapRB=True, crop=False
    )
    _net.setInput(blob)

    try:
        output = _net.forward()
    except Exception as e:
        _yolo_err(f"[YOLO] Error en inferencia: {e}")
        return ""

    t_infer = time.time() - t0

    # YOLOv8 output: [1, 4+nc, N] -> [N, 4+nc]
    if output.ndim == 3:
        output = output[0]
    preds = output.T

    # Post-procesamiento vectorizado (evita loop Python lento en RPi)
    cls_scores = preds[:, 4:]
    max_scores = np.max(cls_scores, axis=1)

    mask = max_scores >= confidence
    if not np.any(mask):
        if os.environ.get("YOLO_DEBUG"):
            _yolo_info(f"[YOLO] Sin detecciones ({t_infer:.2f}s)")
        return ""

    filtered = preds[mask]
    filtered_scores = max_scores[mask]
    filtered_cls = np.argmax(filtered[:, 4:], axis=1)

    cx = filtered[:, 0]
    cy = filtered[:, 1]
    bw = filtered[:, 2]
    bh = filtered[:, 3]
    x1 = cx - bw / 2
    y1 = cy - bh / 2

    boxes_list = np.column_stack([x1, y1, bw, bh]).tolist()
    scores_list = filtered_scores.tolist()

    # IoU un poco mas bajo: letras vecinas no se suprimen entre si
    indices = cv2.dnn.NMSBoxes(boxes_list, scores_list, confidence, 0.45)
    if len(indices) == 0:
        return ""
    indices = indices.flatten()

    det_cx = cx[indices]
    det_bh = bh[indices]
    det_cls = filtered_cls[indices]

    detections = []
    for i in range(len(indices)):
        cls_id = int(det_cls[i])
        if cls_id < len(_classes):
            char = _classes[cls_id].upper()
            if len(char) == 1 and (char.isalpha() or char.isdigit()):
                detections.append((float(det_cx[i]), char, float(det_bh[i])))

    if not detections:
        return ""

    max_h = max(d[2] for d in detections)
    detections = [d for d in detections if d[2] >= max_h * 0.5]

    detections.sort(key=lambda d: d[0])

    text = "".join(d[1] for d in detections)
    if text and _worth_logging_detection(text):
        _yolo_info(f"[YOLO] Detectado: {text} ({len(detections)} chars, {t_infer:.2f}s)")
    return text


# ======================================================================
#  Inferencia via API de Roboflow
# ======================================================================

def _infer_api(plate_img, confidence=40):
    """Ejecuta inferencia usando la API REST de Roboflow."""
    if not _api_key:
        return ""

    if len(plate_img.shape) == 2:
        plate_img = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR)

    _, buffer = cv2.imencode(".jpg", plate_img)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    url = f"{_API_URL}?api_key={_api_key}&confidence={confidence}"

    try:
        req = urllib.request.Request(
            url,
            data=img_b64.encode("utf-8"),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            result = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
        _yolo_err(f"[YOLO] API error: {e}")
        return ""
    except Exception as e:
        _yolo_err(f"[YOLO] Error inesperado: {e}")
        return ""

    predictions = result.get("predictions", [])
    if not predictions:
        return ""

    detections = []
    for pred in predictions:
        char = _normalize_class(pred.get("class", ""))
        if char:
            detections.append((pred.get("x", 0), char, pred.get("height", 0)))

    if not detections:
        return ""

    max_h = max(d[2] for d in detections)
    detections = [d for d in detections if d[2] >= max_h * 0.5]

    detections.sort(key=lambda d: d[0])

    text = "".join(d[1] for d in detections)
    if text and _worth_logging_detection(text):
        _yolo_info(f"[YOLO] Detectado: {text} ({len(detections)} chars)")
    return text
