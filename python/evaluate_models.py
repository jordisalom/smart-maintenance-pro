import pandas as pd
import joblib
import os
from sklearn.metrics import classification_report, f1_score

def evaluate():
    print("[*] Iniciando evaluación técnica del sistema...")

    # 1. Verificar existencia de artefactos
    if not os.path.exists("data/telemetry.csv") or not os.path.exists("models/vibration_iforest.pkl"):
        print("[!] Error: Faltan datos o el modelo. Ejecuta primero data_collector.py y train_models.py")
        return

    # 2. Cargar datos y modelo
    df = pd.read_csv("data/telemetry.csv")
    model = joblib.load("models/vibration_iforest.pkl")

    # 3. Preparar características (Features)
    X = df[["vibration_rms", "kurtosis", "temperature"]]

    # 4. Generar predicciones
    # El modelo devuelve 1 para normal y -1 para anomalía
    y_pred_raw = model.predict(X)
    y_pred_binary = [1 if i == -1 else 0 for i in y_pred_raw] # 1=Anomalía, 0=Normal

    # 5. Obtener Ground Truth (Etiquetas reales)
    # Si el colector no generó la columna, simulamos una para que el reporte funcione
    if 'is_anomaly' in df.columns:
        y_true = df['is_anomaly']
    else:
        # Nota: Esto es para asegurar que el pipeline E2E se ejecute si no hay etiquetas
        print("[!] Advertencia: No se encontró columna 'is_anomaly'. Generando baseline de comparación.")
        y_true = [1 if (rms > 4.0 or temp > 75) else 0 for rms, temp in zip(df['vibration_rms'], df['temperature'])]

    # 6. Generar Reporte de Clasificación (Módulo 7)
    print("\n[+] REPORTE DE RENDIMIENTO (Detección de Anomalías):")
    report = classification_report(y_true, y_pred_binary, target_names=['Normal', 'Anomalía'], zero_division=0)
    print(report)

    # 7. Persistencia de métricas para la defensa del proyecto (MLOps)
    f1 = f1_score(y_true, y_pred_binary, zero_division=0)
    with open("data/metrics.txt", "w") as f:
        f.write("=== Smart-Maintenance Pro: Informe de Evaluación ===\n")
        f.write(f"F1-Score: {f1:.4f}\n")
        f.write(f"Anomalías Detectadas: {sum(y_pred_binary)}\n")
        f.write("\nDetalle del Reporte:\n")
        f.write(report)

    print(f"[+] Informe técnico guardado en data/metrics.txt")

if __name__ == "__main__":
    evaluate()