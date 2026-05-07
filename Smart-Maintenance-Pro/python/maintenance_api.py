import time
import joblib
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import io

# Configuración del API siguiendo la versión de las instrucciones
app = FastAPI(
    title="Smart-Maintenance Pro API",
    description="Servicio de mantenimiento predictivo con fusión multimodal (Sensores + Visión)",
    version="1.0.0"
)

# Carga perezosa (Lazy Loading) de modelos para optimizar memoria
VIB_MODEL_PATH = "models/vibration_iforest.pkl"
VISION_MODEL_PATH = "models/vision_classifier.h5"

models = {"vibration": None, "vision": None}

def load_models():
    """Carga los artefactos de IA si no están en memoria."""
    try:
        if models["vibration"] is None:
            models["vibration"] = joblib.load(VIB_MODEL_PATH)
        if models["vision"] is None:
            # En producción se usaría un modelo optimizado (TFLite/ONNX)
            models["vision"] = tf.keras.models.load_model(VISION_MODEL_PATH)
    except Exception as e:
        print(f"[!] Error cargando modelos: {e}")

@app.get("/health")
async def health_check():
    """Endpoint de salud para MLOps"""
    return {"status": "online", "timestamp": time.time()}

@app.post("/predict")
async def predict_maintenance(
    rms: float,
    kurtosis: float,
    temperature: float,
    image: UploadFile = File(...)
):
    """
    Realiza una predicción multimodal combinando telemetría e imagen.
    Sigue el patrón de Fusión Tardía (Late Fusion).
    """
    start_time = time.time()
    load_models()

    # 1. Procesamiento de Sensores (Isolation Forest)
    # Se espera que los datos ya vengan normalizados desde el Edge
    sensor_input = np.array([[rms, kurtosis, temperature]])
    # Isolation Forest devuelve -1 para anomalías y 1 para normalidad
    vibration_anomaly = models["vibration"].predict(sensor_input)

    # 2. Procesamiento Visual (CNN)
    try:
        contents = await image.read()
        img = Image.open(io.BytesIO(contents)).convert('RGB')
        img = img.resize((224, 224)) # Tamaño estándar MobileNetV2
        img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

        # Simulación de inferencia visual (probabilidad de fallo en rodamiento)
        visual_score = float(models["vision"].predict(img_array))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error procesando imagen: {e}")

    # 3. Lógica de Fusión Tardía y Decisión
    # Combinamos el score estadístico con la probabilidad visual
    status = "OPERACIÓN NORMAL"
    priority = "BAJA"
    recommendation = "Continuar monitoreo estándar"

    is_vib_bad = (vibration_anomaly == -1)
    is_vis_bad = (visual_score > 0.75)

    if is_vib_bad and is_vis_bad:
        status = "CRÍTICO: Fallo inminente detectado"
        priority = "ALTA"
        recommendation = "Programar parada inmediata; inspeccionar rodamiento y lubricación"
    elif is_vib_bad or is_vis_bad:
        status = "ADVERTENCIA: Signos de desgaste"
        priority = "MEDIA"
        recommendation = "Realizar inspección manual en el próximo turno"

    # 4. Observabilidad y Trazabilidad
    latency_ms = (time.time() - start_time) * 1000

    return {
        "asset_id": "MOTOR_PROC_01",
        "timestamp": time.time(),
        "prediction": {
            "status": status,
            "priority": priority,
            "recommendation": recommendation,
            "metrics": {
                "vibration_anomaly": bool(is_vib_bad),
                "visual_failure_probability": round(visual_score, 4)
            }
        },
        "metadata": {
            "latency_ms": round(latency_ms, 2),
            "model_versions": {"vibration": "1.0.0", "vision": "1.0.0"}
        }
    }

if __name__ == "__main__":
    import uvicorn
    # Se lanza en el puerto 8000 siguiendo las instrucciones
    uvicorn.run(app, host="0.0.0.0", port=8000)