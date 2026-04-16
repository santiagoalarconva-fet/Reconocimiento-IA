"""
Modulo de validacion y correccion para placas colombianas.

Formatos soportados:
  - Particulares:  ABC 123  (3 letras + 3 digitos, fondo amarillo)
  - Publicas:      ABC 123  (3 letras + 3 digitos, fondo blanco)
  - Motos:         ABC 12A  (3 letras + 2 digitos + 1 letra, fondo amarillo)
  - Diplomaticas:  ABC 123  (fondo azul, texto blanco)
"""

import re

PLATE_PATTERNS = {
    "particular": re.compile(r"^[A-Z]{3}\s?\d{3}$"),
    "moto": re.compile(r"^[A-Z]{3}\s?\d{2}[A-Z]$"),
}

ASPECT_RATIO_MIN = 1.8
ASPECT_RATIO_MAX = 5.0

MIN_PLATE_AREA_RATIO = 0.005
MAX_PLATE_AREA_RATIO = 0.25

# Correcciones por posicion: cuando un caracter deberia ser letra o digito.
LETTER_CORRECTIONS = {
    "0": "O",
    "1": "I",
    "6": "G",
    "8": "B",
}

DIGIT_CORRECTIONS = {
    "O": "0",
    "o": "0",
    "Q": "0",
    "I": "1",
    "l": "1",
    "S": "5",
    "s": "5",
    "B": "8",
    "G": "6",
    "g": "6",
    "Z": "2",
    "z": "2",
    "T": "7",
}


def _clean_raw_text(text):
    """Elimina caracteres no alfanumericos y convierte a mayusculas."""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", text).upper()
    return cleaned


def _correct_as_car(text):
    """Corrige un texto de 6 caracteres asumiendo formato ABC123."""
    if len(text) != 6:
        return text

    result = []
    for i, ch in enumerate(text):
        if i < 3:
            result.append(LETTER_CORRECTIONS.get(ch, ch))
        else:
            result.append(DIGIT_CORRECTIONS.get(ch, ch))
    return "".join(result)


def _correct_as_moto(text):
    """Corrige un texto de 6 caracteres asumiendo formato ABC12A."""
    if len(text) != 6:
        return text

    result = []
    for i, ch in enumerate(text):
        if i < 3 or i == 5:
            result.append(LETTER_CORRECTIONS.get(ch, ch))
        else:
            result.append(DIGIT_CORRECTIONS.get(ch, ch))
    return "".join(result)


def correct_plate_text(text):
    """Intenta corregir el texto OCR para que encaje en un formato colombiano.

    Retorna (texto_corregido, tipo_placa) o (texto_original, None) si no encaja.
    """
    cleaned = _clean_raw_text(text)

    if len(cleaned) < 5 or len(cleaned) > 7:
        return text.strip(), None

    if len(cleaned) == 7:
        cleaned = cleaned[:6]

    if len(cleaned) == 5:
        return cleaned, None

    car_attempt = _correct_as_car(cleaned)
    if PLATE_PATTERNS["particular"].match(car_attempt):
        formatted = f"{car_attempt[:3]} {car_attempt[3:]}"
        return formatted, "particular"

    moto_attempt = _correct_as_moto(cleaned)
    if PLATE_PATTERNS["moto"].match(moto_attempt):
        formatted = f"{moto_attempt[:3]} {moto_attempt[3:]}"
        return formatted, "moto"

    return cleaned, None


def score_plate_text(text):
    """Puntua que tan probable es que el texto sea una placa colombiana valida.

    Retorna un float entre 0.0 (no es placa) y 1.0 (formato perfecto).
    """
    cleaned = _clean_raw_text(text)

    if len(cleaned) < 4:
        return 0.0

    corrected, plate_type = correct_plate_text(text)

    if plate_type is not None:
        return 1.0

    score = 0.0
    if len(cleaned) == 6:
        score += 0.3
        letters = sum(1 for c in cleaned[:3] if c.isalpha())
        digits = sum(1 for c in cleaned[3:] if c.isdigit())
        score += (letters / 3) * 0.35
        score += (digits / 3) * 0.35

    return score


def is_valid_plate_aspect_ratio(w, h):
    """Verifica si la proporcion ancho/alto es consistente con una placa colombiana."""
    if h == 0:
        return False
    ratio = w / h
    return ASPECT_RATIO_MIN <= ratio <= ASPECT_RATIO_MAX


def is_valid_plate_size(plate_area, frame_area):
    """Verifica si el area de la placa es proporcional al frame."""
    if frame_area == 0:
        return False
    ratio = plate_area / frame_area
    return MIN_PLATE_AREA_RATIO <= ratio <= MAX_PLATE_AREA_RATIO
