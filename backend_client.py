"""
Cliente HTTP para enviar placas al backend (Railway: entry-registrations by plate).

  BACKEND_URL      URL del endpoint (modulo o env BACKEND_URL)
  BACKEND_TOKEN    Token JWT o API (modulo o env); se envia Authorization: Bearer <token>
  BACKEND_TIMEOUT  Segundos (default: 10)

El cuerpo del POST es solo: {"plate": "AB123CD"} (sin espacios), como exige el API.
Sin BACKEND_TOKEN el servidor responde 401 Unauthorized.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional


DEFAULT_TIMEOUT = 10.0

# Nombre de la variable de entorno con la URL del endpoint POST.
BACKEND_URL_ENV = "BACKEND_URL"

# Endpoint (JSON POST con {"plate": "..."}).
BACKEND_URL: Optional[str] = (
    "https://backreconocimientoplacas-production.up.railway.app"
    "/api/v1/entry-registrations/by-plate"
)

# Mismo token que usas en Postman (pestaña Authorization o header Bearer). 401 = falta o invalido.
BACKEND_TOKEN: Optional[str] = None


def _resolved_backend_url() -> str:
    """URL efectiva: modulo BACKEND_URL tiene prioridad sobre os.environ[BACKEND_URL_ENV]."""
    if BACKEND_URL and str(BACKEND_URL).strip():
        return str(BACKEND_URL).strip()
    return (os.environ.get(BACKEND_URL_ENV) or "").strip()


def _resolved_token() -> Optional[str]:
    t = BACKEND_TOKEN
    if t and str(t).strip():
        return str(t).strip()
    return (os.environ.get("BACKEND_TOKEN") or "").strip() or None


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
    token = _resolved_token()
    try:
        timeout = float(os.environ.get("BACKEND_TIMEOUT", str(DEFAULT_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    return BackendConfig(url=url, token=token, timeout=timeout)


def _plate_compact(plate: str) -> str:
    """Misma placa sin espacios, como en el API (ej. BVX 67H -> BVX67H)."""
    return re.sub(r"[^A-Za-z0-9]", "", plate or "").upper()


def _build_payload(plate: str) -> dict[str, Any]:
    return {"plate": _plate_compact(plate)}


def send_plate_sync(
    plate: str,
    plate_type: Optional[str],
    score: float,
    stable: bool,
    config: BackendConfig,
) -> bool:
    """POST JSON al backend. Devuelve True si la respuesta HTTP es 2xx."""
    payload = _build_payload(plate)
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
        extra = ""
        if e.code == 401 and not config.token:
            extra = " (defina BACKEND_TOKEN o backend_client.BACKEND_TOKEN, igual que en Postman)"
        elif e.code == 401:
            extra = " (token invalido o expirado)"
        _log_backend_error(
            f"HTTP {e.code} al enviar placa: {e.reason}{extra}",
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
    on_done: Optional[Callable[[bool], None]] = None,
) -> None:
    """Encola el POST en un hilo daemon (no bloquea video ni OCR).
    on_done(True) se llama si el servidor respondio 2xx; False si error de red/HTTP.
    """

    def _run() -> None:
        ok = send_plate_sync(plate, plate_type, score, stable, config)
        if on_done is not None:
            try:
                on_done(bool(ok))
            except Exception:
                pass

    threading.Thread(target=_run, name="backend-post", daemon=True).start()
