# Documentación Técnica del Proyecto: Clasificador de Residuos (YOLOv8)

Este documento resume la arquitectura, estructura de archivos, repartición del dataset, fórmulas matemáticas, atributos extraídos y flujo de trabajo del proyecto **waste-material-detection**.

---

## 1. Estructura del Proyecto

```text
waste-material-detection/
├── app.py                      # Servidor web Flask y API REST (/api/analyze, /api/model-info, /api/samples)
├── prepare_dataset.py          # Conversión de TACO (COCO) a formato YOLO y división train/val/test
├── train_waste_detector.py     # Entrenamiento, validación y prueba del modelo YOLOv8
├── waste_detector.py           # Motor de inferencia, extracción de atributos y métricas de referencia
├── generate_report.py          # Generación de gráficas y CSV de rendimiento
├── pixi.toml                   # Entorno y tareas reproducibles (prepare, analyze, train, inference, report, web)
├── templates/
│   └── index.html              # Interfaz web minimalista y adaptable (HTML5)
├── static/
│   ├── css/styles.css          # Estilos responsivos (escritorio, tablet y móvil)
│   └── js/app.js               # Lógica de subida, cámara, detección en vivo y gráfico radial SVG
├── test/
│   ├── analyze_dataset.py      # Análisis de desbalance de clases y tamaño de bounding boxes
│   └── test_training.py        # Prueba rápida de entrenamiento (1 época en CPU)
├── TACO/                       # Repositorio e imágenes originales del dataset TACO (1,500 imágenes)
├── data/                       # Dataset procesado en formato YOLO (waste.yaml, images/, labels/)
├── models/                     # Pesos preentrenados base (yolov8n.pt)
├── runs/                       # Salidas de entrenamiento, validación, predicción e inferencia
└── report/                     # Reporte técnico, métricas CSV y figuras de evaluación
```

---

## 2. Dataset y Formas de Repartición

### Clases entrenadas
Las 60 categorías originales del dataset **TACO** se consolidan en **4 clases**:

| ID | Categoría (`name`) | Descripción |
|---:|---|---|
| `0` | `general` | Residuos generales / no reciclables |
| `1` | `plastic` | Botellas, envases, bolsas y envoltorios plásticos |
| `2` | `paper` | Cartón, cajas y bolsas de papel |
| `3` | `metal` | Latas, aluminio y tapas metálicas |

### Repartición (Split)
En `prepare_dataset.py` (`seed=42`) las **1,500 imágenes** y **4,784 anotaciones** se reparten en:

| Conjunto | Proporción | Imágenes | Etiquetas (`.txt`) | Cajas (`bounding boxes`) |
|---|---:|---:|---:|---:|
| `train` | 70% | 1,050 | 1,050 | 3,206 |
| `val` | 20% | 299 | 299 | 1,084 |
| `test` | 10% | 151 | 151 | 494 |

### Distribución de clases en entrenamiento (`train`)
- `plastic`: 1,501 cajas (**46.8%**)
- `general`: 980 cajas (**30.6%**)
- `metal`: 370 cajas (**11.5%**)
- `paper`: 355 cajas (**11.1%**)

---

## 3. Fórmulas Utilizadas

### 3.1 Conversión COCO → YOLO (`prepare_dataset.py`)
Dado un bounding box en formato COCO $[x_{\min}, y_{\min}, w, h]$ sobre una imagen de tamaño $(W_{\text{img}}, H_{\text{img}})$:

$$
x_{\text{center}} = \frac{x_{\min} + \frac{w}{2}}{W_{\text{img}}}, \qquad
y_{\text{center}} = \frac{y_{\min} + \frac{h}{2}}{H_{\text{img}}}
$$

$$
\text{width} = \frac{w}{W_{\text{img}}}, \qquad
\text{height} = \frac{h}{H_{\text{img}}}
$$

### 3.2 Distribución Relativa por Objeto (`waste_detector.py`)
Para cada objeto detectado se extraen los puntajes brutos $s_0, s_1, s_2, s_3$ de las 4 clases antes de NMS y se calcula su distribución normalizada:

$$
\text{dist}_i = \frac{s_i}{\sum_{j=0}^{3} s_j}, \quad i \in \{0, 1, 2, 3\}
$$

### 3.3 Atributos Geométricos y Visuales (`waste_detector.py`)
Para cada recorte de caja $[x_1, y_1, x_2, y_2]$ con ancho $w_{\text{box}} = x_2 - x_1$ y alto $h_{\text{box}} = y_2 - y_1$:

- **Área relativa (%):**
  $$\text{area\_pct} = \frac{w_{\text{box}} \cdot h_{\text{box}}}{W_{\text{img}} \cdot H_{\text{img}}} \times 100$$
- **Relación de aspecto:**
  $$\text{aspect\_ratio} = \frac{w_{\text{box}}}{h_{\text{box}}}$$
- **Brillo y Saturación (%):** a partir del promedio HSV del recorte:
  $$\text{brightness} = \frac{\bar{V}}{255} \times 100, \qquad \text{saturation} = \frac{\bar{S}}{255} \times 100$$
- **Densidad de bordes (%):** porcentaje de píxeles activos tras aplicar el detector de bordes Canny (`umbrales 80, 180`).

### 3.4 Gráfico Radial Comparativo (`static/js/app.js`)
Cada una de las 4 categorías $k \in \{0, 1, 2, 3\}$ se ubica en un ángulo:

$$
\theta_k = -\frac{\pi}{2} + \frac{2\pi k}{4}
$$

Y para un valor normalizado $v_k \in [0, 1]$ y radio máximo $R$:

$$
x_k = c_x + (R \cdot v_k) \cos(\theta_k), \qquad y_k = c_y + (R \cdot v_k) \sin(\theta_k)
$$

- **Polígono Naranja (`#f97316`):** valores de referencia del entrenamiento (`precision`, `map50`, `recall` o `train_share`).
- **Polígono Azul Claro (`#38bdf8`):** puntajes obtenidos de la imagen u objeto evaluado.

---

## 4. Atributos Devueltos por la API (`/api/analyze`)

Cada objeto en `detections[]` incluye:
- `id`: índice secuencial del objeto (`1, 2, ...`).
- `class_id` y `class_name`: categoría más probable (`general`, `plastic`, `paper`, `metal`).
- `confidence`: confianza de la categoría ganadora.
- `scores`: puntajes individuales de las 4 clases entrenadas.
- `normalized_distribution`: proporción relativa entre las 4 clases.
- `bbox_xyxy` y `bbox_norm`: coordenadas en píxeles y normalizadas.
- `features`: `width_px`, `height_px`, `area_pct`, `aspect_ratio`, `mean_rgb`, `mean_hsv`, `brightness`, `saturation`, `edge_density`.

---

## 5. Comandos Principales (`pixi`)

```bash
pixi run prepare    # Convierte TACO a YOLO y genera train/val/test
pixi run analyze    # Analiza desbalance de clases y tamaños de cajas
pixi run train      # Entrena YOLOv8 (por defecto 100 épocas)
pixi run report     # Genera métricas CSV y gráficas de rendimiento
pixi run web        # Inicia la aplicación web Flask en http://localhost:5000
```
