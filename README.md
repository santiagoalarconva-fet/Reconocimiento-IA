=======
opencv-python>=4.5.0
imutils>=0.5.4
numpy>=1.21.0
pytesseract>=0.3.10
Pillow>=9.0.0
inference
# Reconocimiento de Placas Colombianas con Raspberry Pi 4

Sistema de reconocimiento automático de placas vehiculares colombianas (ANPR/LPR) usando **OpenCV** para la detección y **Tesseract OCR** para la lectura de caracteres, diseñado para ejecutarse en **Raspberry Pi 4**.

## Funcionamiento

El proyecto usa un pipeline de dos métodos para máxima precisión:

### Método 1: Detección por color (principal)
1. Convierte la imagen a espacio de color **HSV**
2. Filtra zonas **amarillas** (placas particulares/motos) y **blancas** (servicio público)
3. Busca contornos rectangulares con **aspect ratio** de placa colombiana (~2:1 a 5:1)
4. Lee el texto con OCR y valida el formato colombiano

### Método 2: Detección por contornos (respaldo)
Si el método por color no encuentra resultados, se usa la detección clásica por bordes Canny y contornos rectangulares.

### Post-procesamiento colombiano
- Corrección automática de caracteres confusos (O/0, I/1, S/5, B/8, etc.)
- Validación de formatos: `ABC 123` (carros) y `ABC 12A` (motos)
- Sistema de scoring para seleccionar el mejor candidato
- Mejora de imagen con CLAHE + morfología + multi-PSM para Tesseract

## Placas soportadas

| Tipo | Formato | Fondo | Ejemplo |
|------|---------|-------|---------|
| Particular | ABC 123 | Amarillo | BXG 452 |
| Servicio público | ABC 123 | Blanco | TAQ 789 |
| Moto | ABC 12A | Amarillo | DPK 34B |

## Requisitos

- Raspberry Pi 4 (también funciona en PC para pruebas)
- Python 3.7+
- Cámara (Pi Camera o USB) para modo en vivo
- Tesseract OCR instalado en el sistema

## Instalación en Raspberry Pi

### 1. Instalar dependencias del sistema

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-spa -y
sudo apt install python3-full python3-venv -y
sudo apt install libatlas-base-dev libhdf5-dev libhdf5-serial-dev libgtk-3-dev -y
```

### 2. Crear entorno virtual e instalar paquetes

Raspberry Pi OS (Bookworm) no permite instalar paquetes pip directamente en el sistema. Es necesario usar un entorno virtual:

```bash
cd ~/Documentos/Reconocimiento_IA
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Importante:** Cada vez que abras una terminal nueva, debes activar el entorno antes de ejecutar los scripts:
> ```bash
> cd ~/Documentos/Reconocimiento_IA
> source venv/bin/activate
> ```

## Uso

> Asegúrate de que el entorno virtual esté activado (verás `(venv)` al inicio del prompt).

### Procesar una imagen

```bash
python plate_recognition.py imagen_auto.jpg
```

### Procesar un directorio de imágenes

```bash
python plate_recognition.py carpeta_imagenes/ --save
```

### Modo en vivo con cámara

```bash
python live_recognition.py
```

### Modo en vivo guardando detecciones

```bash
python live_recognition.py --guardar-placas
```

Esto guarda automáticamente cada placa detectada en `placas_detectadas/` con:
- Imagen del frame completo
- Imagen de la placa recortada
- Archivo CSV con timestamp, texto y score de confianza

#### Opciones del modo en vivo

```bash
python live_recognition.py --source 0          # Cámara USB (default)
python live_recognition.py --source video.mp4  # Archivo de video
python live_recognition.py --interval 0.5      # Detectar cada 0.5 segundos
python live_recognition.py --guardar-placas    # Guardar cada detección
```

**Controles durante la ejecución en vivo:**
- `q` - Salir
- `s` - Guardar captura de pantalla
- `r` - Reiniciar texto de placa detectada

## Estructura del Proyecto

```
Reconocimiento_IA/
├── plate_recognition.py   # Reconocimiento en imágenes estáticas
├── live_recognition.py    # Reconocimiento en tiempo real con cámara
├── utils.py               # Detección por color/contornos, OCR mejorado
├── colombia.py            # Validación de formatos colombianos y corrección
├── yolo_reader.py         # Lector de caracteres YOLO (opcional, mejora Q vs O)
├── requirements.txt       # Dependencias de Python
└── README.md              # Este archivo
```

## YOLO: Reconocimiento mejorado de caracteres (opcional)

El sistema puede usar un modelo YOLO de [Roboflow](https://roboflow.com) para detectar caracteres individuales en la placa, mejorando significativamente la precision (especialmente para Q vs O). Tesseract sigue funcionando como fallback si YOLO no esta disponible.

### Configuracion de YOLO

1. **Crear cuenta gratuita** en [roboflow.com](https://roboflow.com)

2. **Obtener API key** en Settings > API Key

3. **Instalar el paquete inference** (ya incluido en requirements.txt):

```bash
pip install inference
```

4. **Ejecutar con YOLO**:

```bash
# Opcion 1: pasar API key como argumento
python live_recognition.py --api-key TU_API_KEY

# Opcion 2: exportar como variable de entorno
export ROBOFLOW_API_KEY="TU_API_KEY"
python live_recognition.py
```

La primera ejecucion descarga el modelo (~6MB) y lo cachea localmente. Las siguientes ejecuciones funcionan sin internet.

> **Sin YOLO**: Si no configuras la API key o no instalas `inference`, el sistema funciona normalmente con Tesseract. No se pierde ninguna funcionalidad existente.

## Limitaciones

- La precisión depende de la calidad, iluminación y orientación de la imagen.
- Funciona mejor con placas frontales/traseras bien visibles y alineadas.
- La detección por color puede verse afectada por objetos amarillos/blancos en el fondo.
- En condiciones de poca luz, el método de respaldo por contornos toma el control.
- Sin YOLO, Tesseract puede confundir Q con O en algunos casos.

## Referencia

Basado en el tutorial de [CircuitDigest: License Plate Recognition using Raspberry Pi and OpenCV](https://circuitdigest.com/microcontroller-projects/license-plate-recognition-using-raspberry-pi-and-opencv), adaptado y optimizado para placas colombianas.
>>>>>>> 25500ee (primer comit)
