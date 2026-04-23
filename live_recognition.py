"""
Reconocimiento de Placas Colombianas en Tiempo Real con Raspberry Pi.

Captura video de la camara conectada y detecta placas continuamente,
optimizado para formatos de placas colombianas (particulares, publicas, motos).
La deteccion OCR corre en un hilo separado para no bloquear el video.
Usa sistema de votacion para corregir caracteres ambiguos como Q/O.

Uso:
    python live_recognition.py
    python live_recognition.py --source 0
    python live_recognition.py --source video.mp4
    python live_recognition.py --guardar-placas
"""

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
from collections import Counter
from datetime import datetime

# Evita avisos del plugin Qt Wayland al usar cv2.imshow en escritorio X11 (tipico en RPi)
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
# Algunas builds de Qt/OpenCV respetan esto antes de inicializar el GUI (reduce ruido en consola)
os.environ.setdefault("QT_LOGGING_RULES", "*.debug=false")

import cv2

import backend_client
import yolo_reader
from colombia import correct_plate_text, score_plate_text
from utils import process_plate


class _FilteredStderr:
    """Oculta avisos benignos de Qt/OpenCV sobre el directorio de fuentes en el wheel de cv2."""

    _SKIP = (
        "QFontDatabase",
        "Qt no longer ships fonts",
        "dejavu-fonts.github.io",
        "Cannot find font directory",
        "cv2/qt/fonts",
    )

    def __init__(self, underlying):
        self._u = underlying

    def write(self, s):
        if isinstance(s, bytes):
            try:
                s = s.decode("utf-8", errors="replace")
            except Exception:
                return self._u.write(s)
        if any(p in s for p in self._SKIP):
            return len(s)
        return self._u.write(s)

    def flush(self):
        self._u.flush()

    def __getattr__(self, name):
        return getattr(self._u, name)


def _install_native_stderr_filter():
    """Intercepta stderr a nivel de fd: Qt (C++) escribe en el fd 2 sin pasar por sys.stderr."""
    if sys.platform == "win32" or not hasattr(os, "dup2"):
        return
    try:
        real_err = os.dup(2)
        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 2)
        os.close(write_fd)
        skip = _FilteredStderr._SKIP

        def _forward():
            buf = b""
            try:
                while True:
                    chunk = os.read(read_fd, 8192)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        try:
                            line_s = line.decode("utf-8", errors="replace")
                        except Exception:
                            line_s = ""
                        if not any(p in line_s for p in skip):
                            os.write(real_err, line + b"\n")
                if buf:
                    line_s = buf.decode("utf-8", errors="replace")
                    if not any(p in line_s for p in skip):
                        os.write(real_err, buf)
            finally:
                try:
                    os.close(read_fd)
                except OSError:
                    pass

        threading.Thread(target=_forward, name="stderr-filter", daemon=True).start()
    except OSError:
        pass


def open_video_capture(source):
    """Abre la camara probando backends V4L2 en Linux (RPi / USB) y otro indice si hace falta."""
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    v4l2 = getattr(cv2, "CAP_V4L2", None)
    any_api = getattr(cv2, "CAP_ANY", 0)
    linux = sys.platform.startswith("linux")

    tries = []
    if isinstance(source, int):
        if linux and v4l2 is not None:
            tries.append((source, v4l2))
        tries.append((source, any_api))
        if source == 0:
            if linux and v4l2 is not None:
                tries.append((1, v4l2))
            tries.append((1, any_api))
    else:
        if linux and v4l2 is not None and str(source).startswith("/dev/"):
            tries.append((source, v4l2))
        tries.append((source, any_api))

    for src, api in tries:
        cap = cv2.VideoCapture(src, api)
        if cap.isOpened():
            return cap
        try:
            cap.release()
        except Exception:
            pass

    return (
        cv2.VideoCapture(source)
        if not isinstance(source, int)
        else cv2.VideoCapture(source, any_api)
    )


def _print_camera_troubleshooting():
    """Siempre a stderr para no mezclar con stdout (ej. pipe a API)."""
    print("[ERROR] No se pudo abrir la fuente de video.", file=sys.stderr)
    print("        Comprueba:", file=sys.stderr)
    print("          - Camara USB bien enchufada; prueba otro puerto USB (preferible USB 2/3 directo al Pi).", file=sys.stderr)
    print("          - Listar dispositivos:  ls -l /dev/video*", file=sys.stderr)
    print("          - Detalle V4L2:        v4l2-ctl --list-devices   (paquete: v4l-utils)", file=sys.stderr)
    print("          - Otra fuente:         python live_recognition.py --source /dev/video1", file=sys.stderr)
    print("          - Pi Camera (CSI): suele ser /dev/video0 tras habilitarla en raspi-config;", file=sys.stderr)
    print("            si usas libcamera, a veces hace falta stack compatible con OpenCV.", file=sys.stderr)
    print("          - Probar captura:      ffmpeg -f v4l2 -i /dev/video0 -frames:v 1 test.jpg", file=sys.stderr)


class PlateVoter:
    """Acumula lecturas recientes y vota por la placa mas probable.

    Cuando Tesseract lee O en vez de Q, las multiples lecturas permiten
    que la correccion colombiana genere las variantes correctas y la
    votacion seleccione la mas consistente.
    """

    def __init__(self, max_readings=5):
        self._readings = []
        self._max = max_readings

    def _similarity(self, a, b):
        """Cuantos caracteres coinciden en la misma posicion."""
        matches = sum(1 for ca, cb in zip(a, b) if ca == cb)
        return matches / max(len(a), len(b), 1)

    def add(self, text):
        if not text:
            return
        normalized = re.sub(r"[^A-Z0-9]", "", text.upper())
        if len(normalized) < 4:
            return

        # Si la nueva lectura es muy diferente a las anteriores, es otra placa
        if self._readings:
            sim = self._similarity(normalized, self._readings[-1])
            if sim < 0.5:
                self._readings.clear()

        self._readings.append(normalized)
        if len(self._readings) > self._max:
            self._readings.pop(0)

    def best(self):
        """Retorna la lectura mas frecuente, corregida al formato colombiano."""
        if not self._readings:
            return "", None

        counts = Counter(self._readings)
        winner = counts.most_common(1)[0][0]

        corrected, p_type = correct_plate_text(winner)
        return corrected, p_type

    def top_count(self):
        """Cuantas veces aparece en la ventana la lectura cruda mas frecuente (antes de corregir)."""
        if not self._readings:
            return 0
        return Counter(self._readings).most_common(1)[0][1]

    def clear(self):
        self._readings.clear()

    def is_stable(self):
        """Hay al menos 2 lecturas iguales seguidas."""
        if len(self._readings) < 2:
            return False
        return self._readings[-1] == self._readings[-2]


class PlateDetector:
    """Ejecuta la deteccion de placas en un hilo separado."""

    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._result_text = ""
        self._result_type = None
        self._result_annotated = None
        self._result_cropped = None
        self._busy = False
        self._has_new_result = False

    def submit_frame(self, frame):
        """Envia un frame para procesar. No bloquea."""
        with self._lock:
            if self._busy:
                return
            self._frame = frame.copy()
            self._busy = True

        t = threading.Thread(target=self._process, daemon=True)
        t.start()

    def _process(self):
        with self._lock:
            frame = self._frame

        try:
            text, annotated, cropped = process_plate(frame)

            with self._lock:
                self._result_text = text or ""
                self._result_annotated = annotated
                self._result_cropped = cropped
                self._has_new_result = True
        except Exception as e:
            print(f"[WARN] Error en deteccion: {e}", file=sys.stderr)
        finally:
            with self._lock:
                self._busy = False

    def get_new_result(self):
        """Retorna resultado si hay uno nuevo, o None."""
        with self._lock:
            if not self._has_new_result:
                return None
            self._has_new_result = False
            return (
                self._result_text,
                self._result_annotated,
                self._result_cropped,
            )

    @property
    def is_busy(self):
        with self._lock:
            return self._busy


def draw_info_overlay(frame, plate_text, plate_type, fps, stable):
    """Dibuja informacion superpuesta en el frame."""
    h, w = frame.shape[:2]

    cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 0), -1)
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}  |  Placas CO",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    if plate_text:
        type_label = plate_type or "detectada"
        check = " OK" if stable else " ..."
        label = f"Placa ({type_label}): {plate_text}{check}"

        color = (0, 100, 0)
        if plate_type == "particular":
            color = (0, 180, 180) if stable else (0, 120, 120)
        elif plate_type == "moto":
            color = (180, 100, 0) if stable else (120, 70, 0)

        cv2.rectangle(frame, (0, h - 50), (w, h), color, -1)
        cv2.putText(
            frame,
            label,
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )

    return frame


def save_plate_detection(frame, cropped, plate_text, output_dir):
    """Guarda la imagen del frame y la placa recortada con timestamp."""
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    safe_text = plate_text.replace(" ", "_")

    frame_path = os.path.join(output_dir, f"{timestamp}_{safe_text}_frame.jpg")
    cv2.imwrite(frame_path, frame)

    if cropped is not None:
        crop_path = os.path.join(output_dir, f"{timestamp}_{safe_text}_placa.jpg")
        cv2.imwrite(crop_path, cropped)

    log_path = os.path.join(output_dir, "detecciones.csv")
    write_header = not os.path.exists(log_path)
    with open(log_path, "a", encoding="utf-8") as f:
        if write_header:
            f.write("timestamp,placa,score,archivo\n")
        score = score_plate_text(plate_text)
        f.write(f"{timestamp},{plate_text},{score:.2f},{frame_path}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Reconocimiento de Placas Colombianas en Tiempo Real - Raspberry Pi"
    )
    parser.add_argument(
        "--source",
        default=0,
        help="Fuente: indice 0/1, o ruta ej. /dev/video0, /dev/video1, o archivo .mp4 (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Ancho del frame de captura (default: 640)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Alto del frame de captura (default: 480)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Segundos entre cada intento de deteccion (default: 1.0)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Modo mas reactivo: intervalo ~0.65s (mas carga en CPU)",
    )
    parser.add_argument(
        "--guardar-placas",
        action="store_true",
        help="Guardar automaticamente cada placa detectada en 'placas_detectadas/'",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ruta al modelo ONNX local (ej: best.onnx). Requiere classes.txt en la misma carpeta.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Roboflow API key para YOLO (o usar env ROBOFLOW_API_KEY)",
    )
    parser.add_argument(
        "--verbose-plates",
        action="store_true",
        help="Imprime y muestra en pantalla tambien lecturas sin formato CO valido (mas ruido)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Silencia INFO y [YOLO]; solo placas validas en stdout (errores en stderr). Para integrar con API.",
    )
    parser.add_argument(
        "--json-output",
        action="store_true",
        help="Cada placa valida es una linea JSON en stdout (activa silencio como --quiet).",
    )
    parser.add_argument(
        "--emit-when-stable",
        action="store_true",
        help="Solo imprime cuando la lectura sea estable (2 crudas iguales seguidas); reduce duplicados al enviar a un API.",
    )
    args = parser.parse_args()

    if args.fast:
        args.interval = min(args.interval, 0.65)

    quiet_mode = args.quiet or args.json_output
    if quiet_mode:
        os.environ["LPR_QUIET"] = "1"

    _install_native_stderr_filter()
    sys.stderr = _FilteredStderr(sys.stderr)

    source = int(args.source) if str(args.source).isdigit() else args.source

    if yolo_reader.init(model_path=args.model, api_key=args.api_key):
        if not quiet_mode:
            print("[INFO] Usando YOLO para reconocimiento de caracteres (Tesseract como fallback).")
    else:
        if not quiet_mode:
            print("[INFO] YOLO no disponible. Usando solo Tesseract para OCR.")

    if not quiet_mode:
        print("[INFO] Iniciando captura de video...")
    cap = open_video_capture(source)

    if not cap.isOpened():
        _print_camera_troubleshooting()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not quiet_mode:
        print("[INFO] Captura iniciada. Presiona 'q' para salir, 's' para guardar captura.")
        print(f"[INFO] Intervalo de deteccion: {args.interval}s")
        print("[INFO] Sistema de votacion activo (acumula lecturas para mayor precision).")
        if args.guardar_placas:
            print("[INFO] Guardado automatico de placas ACTIVADO -> placas_detectadas/")

    backend_cfg = backend_client.load_config()
    if backend_cfg and not quiet_mode:
        print(f"[INFO] Envio al backend activado: {backend_cfg.url}")
    elif not backend_cfg and not quiet_mode:
        print(
            "[INFO] Backend desactivado: sin BACKEND_URL no se envian peticiones HTTP. "
            "Ej.: export BACKEND_URL=https://tu-servidor.com/api/plates"
        )
    if backend_cfg and not backend_cfg.token and not quiet_mode:
        print(
            "[WARN] Falta BACKEND_TOKEN; el API suele responder 401. Mismo token que en Postman (Bearer).",
            file=sys.stderr,
        )

    detector = PlateDetector()
    voter = PlateVoter(max_readings=5)
    last_detection_time = 0
    current_plate_text = ""
    current_plate_type = None
    frame_count = 0
    fps_start_time = time.time()
    fps = 0.0
    capture_count = 0
    last_saved_text = ""
    # Resultado del ultimo POST al backend: True/False (solo en hilo principal)
    backend_result_q: queue.Queue[bool] = queue.Queue()

    def _on_backend_post_done(success: bool) -> None:
        backend_result_q.put(success)

    try:
        while True:
            # Aplicar reset si el envio al API fue 2xx (misma placa puede volver a detectarse luego)
            while True:
                try:
                    if backend_result_q.get_nowait() and backend_cfg:
                        voter.clear()
                        current_plate_text = ""
                        current_plate_type = None
                        last_saved_text = ""
                except queue.Empty:
                    break

            ret, frame = cap.read()
            if not ret:
                if not quiet_mode:
                    print("[INFO] Fin del video o error de lectura.")
                break

            frame_count += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                fps = frame_count / elapsed
                frame_count = 0
                fps_start_time = time.time()

            current_time = time.time()
            if current_time - last_detection_time >= args.interval:
                if not detector.is_busy:
                    last_detection_time = current_time
                    detector.submit_frame(frame)

            new_result = detector.get_new_result()
            if new_result is not None:
                raw_text, annotated, cropped = new_result

                if raw_text and len(raw_text) >= 4:
                    voter.add(raw_text)
                    best_text, best_type = voter.best()

                    if best_text and best_text != current_plate_text:
                        score = score_plate_text(best_text)
                        # Evita un solo frame espurio (ej. OBW590 vs QBW59D) al cambiar de placa
                        confirmed = voter.top_count() >= 2
                        plate_ok = (
                            best_type is not None
                            and confirmed
                            and (not args.emit_when_stable or voter.is_stable())
                        )
                        if quiet_mode:
                            show = plate_ok
                        else:
                            show = args.verbose_plates or (
                                best_type is not None and confirmed
                            )
                        if show:
                            current_plate_text = best_text
                            current_plate_type = best_type
                            if args.json_output:
                                rec = {
                                    "plate": best_text,
                                    "type": best_type,
                                    "score": round(float(score), 4),
                                    "stable": voter.is_stable(),
                                    "ts": datetime.now().isoformat(timespec="seconds"),
                                }
                                print(json.dumps(rec, ensure_ascii=False))
                            else:
                                type_str = f" ({best_type})" if best_type else ""
                                stable_str = " [estable]" if voter.is_stable() else ""
                                print(
                                    f"[DETECTADA] Placa{type_str}: {best_text}  (score: {score:.2f}){stable_str}"
                                )
                            if backend_cfg:
                                backend_client.send_plate_async(
                                    best_text,
                                    best_type,
                                    score,
                                    voter.is_stable(),
                                    backend_cfg,
                                    on_done=_on_backend_post_done,
                                )

                    if (
                        args.guardar_placas
                        and voter.is_stable()
                        and best_text != last_saved_text
                        and best_type is not None
                    ):
                        save_plate_detection(
                            frame, cropped, best_text, "placas_detectadas"
                        )
                        last_saved_text = best_text

            display = draw_info_overlay(
                frame.copy(), current_plate_text, current_plate_type, fps,
                voter.is_stable(),
            )
            cv2.imshow("Reconocimiento de Placas CO - Raspberry Pi", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                capture_count += 1
                filename = f"captura_{capture_count}.jpg"
                cv2.imwrite(filename, frame)
                if not quiet_mode:
                    print(f"[INFO] Captura guardada: {filename}")
            elif key == ord("r"):
                current_plate_text = ""
                current_plate_type = None
                voter.clear()
                if not quiet_mode:
                    print("[INFO] Texto de placa reiniciado.")

    except KeyboardInterrupt:
        if not quiet_mode:
            print("\n[INFO] Detenido por el usuario.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if not quiet_mode:
            print("[INFO] Recursos liberados.")


if __name__ == "__main__":
    main()
