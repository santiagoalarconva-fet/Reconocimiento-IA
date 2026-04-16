import concurrent.futures
import os

import cv2
import imutils
import numpy as np
import pytesseract

import yolo_reader
from colombia import (
    correct_plate_text,
    is_valid_plate_aspect_ratio,
    is_valid_plate_size,
)

# --- Rangos HSV para placas colombianas ---
YELLOW_LOWER = np.array([18, 80, 80])
YELLOW_UPPER = np.array([35, 255, 255])
WHITE_LOWER = np.array([0, 0, 180])
WHITE_UPPER = np.array([180, 50, 255])

# Candidatos por color a evaluar con OCR (1 = mas rapido; 2 = mas robusto si hay ruido)
_MAX_COLOR_CANDIDATES = max(1, min(3, int(os.environ.get("PLATE_COLOR_CANDIDATES", "1"))))

_ocr_pool = None


def _ocr_executor():
    global _ocr_pool
    if _ocr_pool is None:
        _ocr_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="ocr"
        )
    return _ocr_pool


# ==========================================================================
#  Preprocesamiento
# ==========================================================================

def preprocess_image(img, width=620, height=480):
    """Redimensiona y convierte la imagen a escala de grises."""
    img = cv2.resize(img, (width, height))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    return img, gray


# ==========================================================================
#  Deteccion por color (metodo principal para placas colombianas)
# ==========================================================================

def _create_color_mask(hsv):
    """Crea mascara combinada para amarillo y blanco."""
    mask_yellow = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    mask_white = cv2.inRange(hsv, WHITE_LOWER, WHITE_UPPER)
    combined = cv2.bitwise_or(mask_yellow, mask_white)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

    return combined


def detect_plate_by_color(img):
    """Detecta candidatos de placa filtrando por color amarillo/blanco en HSV.

    Retorna lista de contornos candidatos filtrados por aspect ratio y tamano.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = _create_color_mask(hsv)

    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    if not cnts:
        return []

    frame_area = img.shape[0] * img.shape[1]
    candidates = []

    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)

        if not is_valid_plate_aspect_ratio(w, h):
            continue
        if not is_valid_plate_size(w * h, frame_area):
            continue

        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) >= 4:
            candidates.append((cv2.contourArea(c), approx, (x, y, w, h)))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


# ==========================================================================
#  Deteccion por contornos (metodo de respaldo)
# ==========================================================================

def detect_edges(gray):
    """Aplica deteccion de bordes Canny a la imagen en escala de grises."""
    return cv2.Canny(gray, 30, 200)


def find_plate_contour(edged):
    """Busca el contorno rectangular que corresponde a la placa.

    Retorna el contorno de 4 puntos si lo encuentra, o None.
    """
    cnts = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]

    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.018 * peri, True)
        if len(approx) == 4:
            return approx

    return None


# ==========================================================================
#  Extraccion y mejora de la region de la placa
# ==========================================================================

def extract_plate_region(img, gray, contour):
    """Recorta la region de la placa usando una mascara."""
    mask = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(mask, [contour], 0, 255, -1)

    (x, y) = np.where(mask == 255)
    (topx, topy) = (np.min(x), np.min(y))
    (bottomx, bottomy) = (np.max(x), np.max(y))

    cropped = gray[topx : bottomx + 1, topy : bottomy + 1]
    return cropped


def extract_plate_rect(gray, x, y, w, h):
    """Recorta la region de la placa usando bounding rect directo."""
    return gray[y : y + h, x : x + w]


def enhance_plate_for_ocr(cropped):
    """Mejora la imagen recortada de la placa para Tesseract.

    - Escala 2x con INTER_CUBIC para preservar detalles finos
    - CLAHE para normalizar iluminacion
    - Umbral Otsu para binarizar
    """
    scaled = cv2.resize(cropped, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    scaled = clahe.apply(scaled)

    _, thresh = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh


# ==========================================================================
#  Lectura OCR con Tesseract
# ==========================================================================

def _clean_ocr(text):
    """Limpia texto OCR a solo alfanumericos en mayuscula."""
    import re
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


def _yolo_prefix_trustworthy(yolo):
    """True si las primeras 3 letras de YOLO parecen razonables (no ruido tipo CC/VVV)."""
    if len(yolo) < 3:
        return False
    prefix = yolo[:3]
    if not all(c.isalpha() for c in prefix):
        return False
    if prefix[0] == prefix[1] == prefix[2]:
        return False
    if prefix[0] == prefix[1]:
        return False
    return True


def _merge_yolo_tesseract(yolo_raw, tess_raw):
    """Combina YOLO (mejor en letras/Q) con Tesseract (mejor en digitos/D).

    Toma las primeras 3 letras de YOLO y los ultimos 3 caracteres de
    Tesseract, combinando las fortalezas de cada motor.
    Funciona incluso si YOLO devuelve solo 3-5 caracteres.
    """
    yolo = _clean_ocr(yolo_raw)
    tess = _clean_ocr(tess_raw)

    if len(yolo) < 3 or len(tess) != 6:
        return None
    if not _yolo_prefix_trustworthy(yolo):
        return None

    yolo_letters = yolo[:3]
    tess_digits = tess[3:6]

    # Particular (ABC 123): letras de YOLO + digitos de Tesseract
    car_text = yolo_letters + tess_digits
    corrected, p_type = correct_plate_text(car_text)
    if p_type is not None:
        return corrected

    # Moto (ABC 12A): letras de YOLO + digitos de Tesseract + ultima letra
    last_char = tess[5]
    if len(yolo) >= 6 and yolo[5].isalpha():
        last_char = yolo[5]
    moto_text = yolo_letters + tess[3:5] + last_char
    corrected, p_type = correct_plate_text(moto_text)
    if p_type is not None:
        return corrected

    return None


def read_plate_text(cropped, enhance=True):
    """Lee el texto de la placa combinando YOLO y Tesseract.

    Ejecuta ambos motores y combina sus fortalezas:
    - YOLO es mejor detectando letras (especialmente Q vs O)
    - Tesseract es mejor en digitos y caracteres como D

    Con YOLO activo, YOLO y Tesseract corren en paralelo (menor latencia en RPi).

    Si solo uno esta disponible, lo usa directamente.
    """
    if enhance:
        processed = enhance_plate_for_ocr(cropped)
    else:
        processed = cropped

    whitelist = "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    config = f"--psm 7 {whitelist}"

    yolo_raw = ""
    tess_raw = ""

    if yolo_reader.is_available():

        def _run_yolo():
            return yolo_reader.read_chars(cropped)

        def _run_tess():
            try:
                return pytesseract.image_to_string(processed, config=config).strip()
            except Exception:
                return ""

        ex = _ocr_executor()
        fy = ex.submit(_run_yolo)
        ft = ex.submit(_run_tess)
        yolo_raw = fy.result()
        tess_raw = ft.result()
    else:
        try:
            tess_raw = pytesseract.image_to_string(processed, config=config).strip()
        except Exception:
            pass

    # Caso 1: ambos disponibles -> combinar letras YOLO + digitos Tesseract
    yolo_clean = _clean_ocr(yolo_raw) if yolo_raw else ""
    if (
        yolo_raw
        and len(yolo_clean) >= 3
        and _yolo_prefix_trustworthy(yolo_clean)
        and tess_raw
    ):
        merged = _merge_yolo_tesseract(yolo_raw, tess_raw)
        if merged:
            return merged

    # Caso 2: solo YOLO valido (6+ chars con formato valido y prefijo coherente)
    if yolo_raw and len(yolo_clean) >= 6 and _yolo_prefix_trustworthy(yolo_clean):
        corrected, p_type = correct_plate_text(yolo_raw)
        if p_type is not None:
            return corrected

    # Caso 3: solo Tesseract
    if tess_raw:
        corrected, _ = correct_plate_text(tess_raw)
        return corrected

    return ""


# ==========================================================================
#  Pipeline completo
# ==========================================================================

def process_plate(img):
    """Pipeline completo optimizado para placas colombianas.

    1. Intenta deteccion por color (amarillo/blanco) como metodo principal.
    2. Si falla, cae al metodo clasico de contornos como respaldo.
    3. Aplica correccion de formato colombiano al resultado OCR.

    Retorna (texto, imagen_con_contorno, imagen_recortada) o
    (None, imagen_original, None) si no se detecta placa.
    """
    img, gray = preprocess_image(img)

    # --- Metodo 1: Deteccion por color (top N candidatos, N=1 por defecto = mas rapido) ---
    color_candidates = detect_plate_by_color(img)

    if color_candidates:
        for _, contour, (x, y, w, h) in color_candidates[:_MAX_COLOR_CANDIDATES]:
            cropped = extract_plate_rect(gray, x, y, w, h)
            if cropped.size == 0:
                continue
            text = read_plate_text(cropped)
            if text and len(text) >= 4:
                cv2.drawContours(img, [contour], -1, (0, 255, 0), 3)
                return text, img, cropped

    # --- Metodo 2: Respaldo por contornos ---
    edged = detect_edges(gray)
    contour = find_plate_contour(edged)

    if contour is None:
        return None, img, None

    cv2.drawContours(img, [contour], -1, (0, 255, 0), 3)
    cropped = extract_plate_region(img, gray, contour)
    text = read_plate_text(cropped)

    return text, img, cropped
