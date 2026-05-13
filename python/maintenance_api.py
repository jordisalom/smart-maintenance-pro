from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time
import io
import numpy as np
import joblib
import tensorflow as tf
from PIL import Image

app = FastAPI(
    title="Smart-Maintenance Pro API",
    description="Servicio de mantenimiento predictivo con fusión multimodal (Sensores + Visión)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

VIB_MODEL_PATH = "models/vibration_iforest.pkl"
VISION_MODEL_PATH = "models/vision_classifier.h5"

models = {"vibration": None, "vision": None}

def load_models():
    try:
        if models["vibration"] is None:
            models["vibration"] = joblib.load(VIB_MODEL_PATH)

        if models["vision"] is None:
            models["vision"] = tf.keras.models.load_model(VISION_MODEL_PATH)

    except Exception as e:
        print(f"[!] Error cargando modelos: {e}")

@app.get("/health")
async def health_check():
    return {"status": "online", "timestamp": time.time()}

# -----------------------------
# PREDICT
# -----------------------------
@app.post("/predict")
async def predict_maintenance(
    rms: float = Form(...),
    kurtosis: float = Form(...),
    temperature: float = Form(...),
    image: UploadFile = File(None)
):
    start_time = time.time()
    load_models()

    # -------------------------
    # 1. SENSOR MODEL
    # -------------------------
    sensor_input = np.array([[rms, kurtosis, temperature]])
    vibration_anomaly = models["vibration"].predict(sensor_input)[0]

    is_vib_bad = (vibration_anomaly == -1)

    # -------------------------
    # 2. VISION MODEL (OPTIONAL)
    # -------------------------
    visual_score = 0.0
    is_vis_bad = False

    if image is not None:
        contents = await image.read()

        if len(contents) > 0:
            try:
                img = Image.open(io.BytesIO(contents)).convert("RGB")
                img = img.resize((224, 224))

                img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

                pred = models["vision"].predict(img_array)

                # soporte para [[x]] o [x]
                visual_score = float(np.array(pred).squeeze())

                is_vis_bad = visual_score > 0.75

            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Error procesando imagen: {e}"
                )

    # -------------------------
    # 3. FUSION LOGIC
    # -------------------------
    status = "OPERACIÓN NORMAL"
    priority = "BAJA"
    recommendation = "Continuar monitoreo estándar"

    if is_vib_bad and is_vis_bad:
        status = "CRÍTICO: Fallo inminente detectado"
        priority = "ALTA"
        recommendation = "Parada inmediata y revisión completa"

    elif is_vib_bad or is_vis_bad:
        status = "ADVERTENCIA: Desgaste detectado"
        priority = "MEDIA"
        recommendation = "Inspección en próximo mantenimiento"

    # -------------------------
    # 4. METRICS
    # -------------------------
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
            "model_versions": {
                "vibration": "1.0.0",
                "vision": "1.0.0"
            }
        }
    }

# -----------------------------
# RUN SERVER
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)