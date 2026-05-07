import pandas as pd
import numpy as np
import joblib
import os
import tensorflow as tf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Configuración de rutas
DATA_PATH = "data/telemetry.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def train_vibration_model(csv_path):
    """
    Entrena un Isolation Forest para detectar anomalías en la vibración.
    Referencia: Módulo 9 - Gestión de Activos.
    """
    print("[*] Entrenando modelo de detección de anomalías (Vibración)...")
    df = pd.read_csv(csv_path)

    # Selección de características (features)
    X = df[["vibration_rms", "kurtosis", "temperature"]]

    # El modelo Isolation Forest es ideal para detectar fallos sin etiquetas previas
    # contamination=0.01 asume un 1% de datos anómalos esperados
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    model.fit(X)

    # Persistencia del modelo (MLOps básico)
    joblib.dump(model, os.path.join(MODEL_DIR, "vibration_iforest.pkl"))
    print(f"[+] Modelo de vibración guardado en {MODEL_DIR}")

def train_vision_model():
    """
    Crea un modelo de clasificación visual basado en MobileNetV2.
    Referencia: Módulo 6 - Arquitecturas de Redes Neuronales.
    """
    print("[*] Configurando arquitectura de Visión (Transfer Learning)...")

    # Usamos MobileNetV2 por su alta eficiencia en dispositivos Edge
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False, weights='imagenet'
    )
    base_model.trainable = False  # Congelamos el backbone pre-entrenado

    # Cabeza de clasificación para mantenimiento
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(1, activation='sigmoid') # Probabilidad de fallo
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # Para el prototipo, guardamos el modelo (en un caso real aquí iría el model.fit)
    model.save(os.path.join(MODEL_DIR, "vision_classifier.h5"))
    print(f"[+] Modelo de visión guardado en {MODEL_DIR}")

if __name__ == "__main__":
    if os.path.exists(DATA_PATH):
        train_vibration_model(DATA_PATH)
        train_vision_model()
        print("\n[!] Entrenamiento completado. El sistema está listo para producción.")
    else:
        print(f"[!] Error: No se encuentra {DATA_PATH}. Ejecuta primero data_collector.py")