# 🛠️ Smart-Maintenance Pro — Guía de Instalación y Arranque

Este proyecto implementa un sistema de **mantenimiento predictivo industrial** mediante la **fusión multimodal** de:

* 📡 Telemetría de sensores (vibración y temperatura)
* 👁️ Visión artificial de componentes

---

## 📁 0. Estructura de carpetas

El proyecto sigue una organización disciplinada del ciclo de vida del software:

```
├─ data/          # telemetry.csv (Dataset generado)
├─ python/        # data_collector.py · train_models.py · maintenance_api.py · evaluate_models.py
├─ models/        # vibration_iforest.pkl · vision_classifier.h5 (Modelos IA)
└─ web/           # index.html · style.css · script.js (Dashboard)
```

---

## ⚙️ 1. Requisitos del sistema

* **Python ≥ 3.10**

  ```bash
  python --version
  ```

* 🌐 Navegador moderno (Chrome, Edge o Firefox)

* 🪟 **Windows (opcional):**
  Activar *Long Path Support* para evitar problemas con TensorFlow

---

## 🐍 2. Preparar el entorno (Python)

Accede a la carpeta del proyecto y ejecuta:

```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno
# Windows:
.\venv\Scripts\activate

# Linux/macOS:
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

---

## ▶️ 3. Ejecución del sistema

Sigue este orden para garantizar la trazabilidad:

### 1. Generar telemetría

Simula **24h de operación industrial** con un **1% de anomalías**.

```bash
# Ejecutar desde la raíz: Genera el dataset en data/telemetry.csv
python python/data_collector.py --out data/telemetry.csv --hours 24 --interval 15
```

### 2. Entrenar modelos

Se generan:

* Detector de anomalías → *Isolation Forest*
* Clasificador de visión → *MobileNetV2*

```bash
# Procesa los datos y guarda los archivos .pkl y .h5 en models/
python python/train_models.py
```

### 3. Evaluación Técnica

```bash
# Genera el reporte de precisión y recalada
python python/evaluate_models.py
```

### 4. Lanzar API de Mantenimiento

```bash
python -m uvicorn python.maintenance_api:app --reload --port 8000
```

* Prueba de salud: Abre en tu navegador http://localhost:8000/health. Debes ver {"status": "online"}
* Prueba de contrato (Swagger): Ve a http://localhost:8000/docs y prueba el endpoint /predict subiendo una imagen y valores altos de RMS (> 4.0) para forzar una alerta

### 4. Abrir Dashboard

Abre el archivo:

```
web/index.html
```

---

## 🌐 4. Endpoints del Servicio (API)

El backend de IA está diseñado bajo el patrón **Contract-First**, exponiendo interfaces estandarizadas para integración con sistemas industriales y el dashboard.

**Servicio base:**

```
http://localhost:8000
```

| Endpoint   | Método | Propósito                                 | Formato de salida               |
| ---------- | ------ | ----------------------------------------- | ------------------------------- |
| `/docs`    | GET    | Documentación interactiva (Swagger)       | UI para pruebas de contrato     |
| `/health`  | GET    | Healthcheck de MLOps                      | `{"status": "online", ...}`     |
| `/predict` | POST   | Inferencia multimodal (sensores + visión) | Diagnóstico, RUL y acción       |
| `/redoc`   | GET    | Documentación técnica detallada           | Especificación OpenAPI completa |

---

### 🛠️ Cómo realizar pruebas de integración

Para validar la **latencia de decisión (DL)** y la robustez del modelo:

1. Accede a:

   ```
   http://localhost:8000/docs
   ```
2. Utiliza el endpoint `/predict`
3. Envía:

    * Datos de telemetría (`rms`, `kurtosis`, `temperature`)
    * Imagen de inspección

**Resultado esperado:**
El sistema devuelve un **Contrato de Decisión en JSON** que incluye:

* Estado del activo
* Recomendación técnica
* Versión del modelo (trazabilidad E2E)

**Nota:**
Si accedes a `/` y obtienes:

```json
{"detail": "Not Found"}
```

es completamente normal.
El API está diseñado como servicio de procesamiento, no como web estática.

---

## 🧪 5. Protocolo de pruebas y simulación

### A. Prueba de API (Swagger)

1. Accede a:

   ```
   http://localhost:8000/docs
   ```
2. Endpoint: `POST /predict`
3. Pulsa **"Try it out"**
4. Introduce valores:

```json
{
  "rms": 5.2,
  "kurtosis": 9.5,
  "temperature": 82.0
}
```

**Resultado esperado:**

* Estado: 🔴 `CRÍTICO`
* Acción: parada inmediata del activo

---

### B. Simulación de fallo en Dashboard

1. Abre:

   ```
   web/script.js
   ```
2. Localiza la función:

   ```js
   updateSensors()
   ```
3. Modifica valores para forzar anomalía
4. Ejecuta análisis desde el Dashboard

**Resultado esperado:**

* Panel en 🔴 ROJO
* Prioridad: **ALTA**

---

## 📊 6. Métricas de calidad de negocio (KPI)

El sistema se evalúa con indicadores clave de Industria 4.0:

* ⚙️ **OEE (Overall Equipment Effectiveness)**
  Mejora al evitar micro-paradas no planificadas

* 🔧 **MTBF (Mean Time Between Failures)**
  Incremento de la fiabilidad del activo

* 🎯 **AUPRC (Area Under Precision-Recall Curve)**
  Precisión en la detección de fallos críticos
  (especialmente relevante por el desbalanceo de anomalías)

---

## 🚀 Notas finales

* Implementa **fusión multimodal tardía**
* Diseñado para entornos industriales reales
* Preparado para escalar hacia arquitecturas **IIoT**

---
