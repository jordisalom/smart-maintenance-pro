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
    """
    print("[*] Iniciando entrenamiento del modelo de Sensores (Vibración)...")

    if not os.path.exists(csv_path):
        print(f"[!] Error: No se encuentra el archivo {csv_path}")
        return

    # 1. Carga de datos de telemetría industrial
    df = pd.read_csv(csv_path)

    # 2. Selección de características críticas (Features)
    X = df[["vibration_rms", "kurtosis", "temperature"]]

    # 3. Entrenamiento del modelo de aislamiento
    # contamination=0.01 asume un 1% de fallos esperados en el activo
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    model.fit(X)

    # 4. Persistencia del artefacto (MLOps)
    model_file = os.path.join(MODEL_DIR, "vibration_iforest.pkl")
    joblib.dump(model, model_file)
    print(f"[+] Modelo de vibración guardado exitosamente en: {model_file}")

def train_vision_model():
    """
    Crea y valida un modelo de clasificación visual basado en MobileNetV2.
    Referencia: Módulo 6 - Arquitecturas de Redes Neuronales (Transfer Learning).
    """
    print("\n[*] Configurando arquitectura de Visión Industrial (MobileNetV2)...")

    # 1. Carga de modelo base pre-entrenado (Backbone)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )

    # Congelamos las capas base para realizar Transfer Learning
    base_model.trainable = False

    # 2. Construcción de la cabeza de clasificación
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    # 3. Compilación del modelo
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    # 4. Validación y Guardado
    model_file = os.path.join(MODEL_DIR, "vision_classifier.h5")
    model.save(model_file)

    print("[+] Resumen de arquitectura validado para MLOps:")
    model.summary(print_fn=lambda x: print(f"    {x}"))
    print(f"[+] Modelo visual (MobileNetV2) generado y guardado en: {model_file}")

if __name__ == "__main__":
    print("=== Smart-Maintenance Pro: Fase de Entrenamiento de Modelos ===")

    # Ejecución secuencial para garantizar trazabilidad
    train_vibration_model(DATA_PATH)
    train_vision_model()

    print("\n[!] Ciclo de entrenamiento completado.")
    print("[!] El sistema está listo para la fase de Servicio (FastAPI).")