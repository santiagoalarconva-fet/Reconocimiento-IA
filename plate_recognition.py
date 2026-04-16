"""
Reconocimiento de Placas Colombianas con OpenCV y Tesseract OCR.

Procesa una imagen estatica para detectar y leer la placa.
Optimizado para formatos colombianos (particulares, publicas, motos).

Uso:
    python plate_recognition.py imagen.jpg
    python plate_recognition.py carpeta_imagenes/ --save
"""

import argparse
import os
import sys

import cv2

import yolo_reader
from colombia import correct_plate_text, score_plate_text
from utils import process_plate


def process_single_image(image_path, show=True, save_output=False):
    """Procesa una sola imagen y muestra/guarda los resultados."""
    if not os.path.isfile(image_path):
        print(f"[ERROR] No se encontro el archivo: {image_path}")
        return None

    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"[ERROR] No se pudo leer la imagen: {image_path}")
        return None

    text, annotated, cropped = process_plate(img)

    if text:
        corrected, p_type = correct_plate_text(text)
        score = score_plate_text(corrected)
        type_str = f" ({p_type})" if p_type else ""
        print(f"[OK] {os.path.basename(image_path)} -> Placa{type_str}: {corrected}  (score: {score:.2f})")
        text = corrected
    else:
        print(f"[--] {os.path.basename(image_path)} -> No se detecto placa")

    if save_output and text and cropped is not None:
        output_dir = "resultados"
        os.makedirs(output_dir, exist_ok=True)

        base = os.path.splitext(os.path.basename(image_path))[0]
        cv2.imwrite(os.path.join(output_dir, f"{base}_detectada.jpg"), annotated)
        cv2.imwrite(os.path.join(output_dir, f"{base}_placa.jpg"), cropped)
        print(f"    Resultados guardados en '{output_dir}/'")

    if show:
        cv2.imshow("Imagen Original con Deteccion", annotated)
        if cropped is not None:
            cv2.imshow("Placa Recortada", cropped)
        print("Presiona cualquier tecla para continuar...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return text


def main():
    parser = argparse.ArgumentParser(
        description="Reconocimiento de Placas Vehiculares - Raspberry Pi + OpenCV"
    )
    parser.add_argument(
        "input",
        help="Ruta a una imagen o directorio con imagenes",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="No mostrar ventanas de visualizacion (util en modo headless)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Guardar imagenes con resultados en carpeta 'resultados/'",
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
    args = parser.parse_args()

    if yolo_reader.init(model_path=args.model, api_key=args.api_key):
        print("[INFO] Usando YOLO para reconocimiento de caracteres.")
    else:
        print("[INFO] Usando Tesseract para OCR.")

    show = not args.no_show

    if os.path.isdir(args.input):
        extensions = (".jpg", ".jpeg", ".png", ".bmp")
        images = [
            os.path.join(args.input, f)
            for f in sorted(os.listdir(args.input))
            if f.lower().endswith(extensions)
        ]

        if not images:
            print(f"No se encontraron imagenes en: {args.input}")
            sys.exit(1)

        print(f"Procesando {len(images)} imagenes de '{args.input}'...\n")
        results = {}
        for img_path in images:
            text = process_single_image(img_path, show=show, save_output=args.save)
            results[os.path.basename(img_path)] = text

        print("\n--- Resumen ---")
        detected = sum(1 for v in results.values() if v)
        print(f"Total: {len(results)} | Detectadas: {detected} | Fallidas: {len(results) - detected}")
    else:
        process_single_image(args.input, show=show, save_output=args.save)


if __name__ == "__main__":
    main()
