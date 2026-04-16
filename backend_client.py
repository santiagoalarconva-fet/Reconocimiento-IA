"""
Cliente HTTP para enviar placas detectadas a un backend externo.

URL del API (en este orden de prioridad):
  1. Variable de modulo BACKEND_URL (si la asignas antes de load_config / envio)
  2. Variable de entorno BACKEND_URL (nombre en BACKEND_URL_ENV)

  BACKEND_TOKEN    Opcional: se envia como Authorization: Bearer <token>
  BACKEND_TIMEOUT  Segundos para la peticion (default: 10)

Cuerpo JSON de cada POST (application/json):

  plate   Texto con espacio, ej. "QBW 59D"
  type    "particular" | "moto" | ...
  score   float 0..1
  stable  bool
  ts      ISO 8601

Los envios se hacen en un hilo aparte para no bloquear la captura en la Raspberry Pi.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional


DEFAULT_TIMEOUT = 10.0

# Nombre de la variable de entorno con la URL del endpoint POST.
BACKEND_URL_ENV = "BACKEND_URL"

# Asigna aqui la URL si prefieres no usar solo entorno, ej. desde otro script:
#   import backend_client
#   backend_client.BACKEND_URL = "https://servidor.com/api/plates"
BACKEND_URL: Optional[str] = None


def _resolved_backend_url() -> str:
    """URL efectiva: modulo BACKEND_URL tiene prioridad sobre os.environ[BACKEND_URL_ENV]."""
    if BACKEND_URL and str(BACKEND_URL).strip():
        return str(BACKEND_URL).strip()
    return (os.environ.get(BACKEND_URL_ENV) or "").strip()


@dataclass
class BackendConfig:
    url: str
    token: Optional[str] = None
    timeout: float = DEFAULT_TIMEOUT


def load_config() -> Optional[BackendConfig]:
    """Lee URL (modulo o entorno), BACKEND_TOKEN, BACKEND_TIMEOUT. Sin URL no hay cliente activo."""
    url = _resolved_backend_url()
    if not url:
        return None
    token = (os.environ.get("BACKEND_TOKEN") or "").strip() or None
    try:
        timeout = float(os.environ.get("BACKEND_TIMEOUT", str(DEFAULT_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    return BackendConfig(url=url, token=token, timeout=timeout)


def _build_payload(
    plate: str,
    plate_type: Optional[str],
    score: float,
    stable: bool,
) -> dict[str, Any]:
    return {
        "plate": plate,
        "type": plate_type,
        "score": float(score),
        "stable": bool(stable),
        "ts": datetime.now().isoformat(timespec="seconds"),
    }


def send_plate_sync(
    plate: str,
    plate_type: Optional[str],
    score: float,
    stable: bool,
    config: BackendConfig,
) -> bool:
    """POST JSON al backend. Devuelve True si la respuesta HTTP es 2xx."""
    payload = _build_payload(plate, plate_type, score, stable)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    req = urllib.request.Request(
        config.url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "Reconocimiento_IA/1.0",
        },
    )
    if config.token:
        req.add_header("Authorization", f"Bearer {config.token}")

    try:
        with urllib.request.urlopen(req, timeout=config.timeout) as resp:
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as e:
        _log_backend_error(
            f"HTTP {e.code} al enviar placa: {e.reason}",
            payload,
        )
        return False
    except urllib.error.URLError as e:
        _log_backend_error(f"Error de red al enviar placa: {e.reason}", payload)
        return False
    except OSError as e:
        _log_backend_error(f"Error al enviar placa: {e}", payload)
        return False


def _log_backend_error(msg: str, payload: dict[str, Any]) -> None:
    """Errores siempre a stderr para no mezclar con stdout en modo --quiet."""
    import sys

    line = json.dumps(payload, ensure_ascii=False)
    print(f"[BACKEND] {msg} | payload: {line}", file=sys.stderr)


def send_plate_async(
    plate: str,
    plate_type: Optional[str],
    score: float,
    stable: bool,
    config: BackendConfig,
) -> None:
    """Encola el POST en un hilo daemon (no bloquea video ni OCR)."""

    def _run() -> None:
        send_plate_sync(plate, plate_type, score, stable, config)

    threading.Thread(target=_run, name="backend-post", daemon=True).start()
