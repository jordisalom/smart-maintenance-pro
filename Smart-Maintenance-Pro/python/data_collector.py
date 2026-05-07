import pandas as pd
import numpy as np
import argparse
import json
import os
from datetime import datetime, timedelta

def simulate_telemetry(hours, interval_sec):
    """
    Genera datos sintéticos de vibración y temperatura siguiendo
    patrones industriales comunes.
    """
    total_samples = int((hours * 3600) / interval_sec)
    start_time = datetime.now() - timedelta(hours=hours)

    timestamps = [start_time + timedelta(seconds=i * interval_sec) for i in range(total_samples)]

    # Simulación de parámetros físicos
    # Vibración RMS: Normal ~0.5-2.0. Aumenta con desalineación.
    vibration_rms = np.random.normal(1.2, 0.2, total_samples)

    # Kurtosis: Normal ~3.0. Picos indican impactos en rodamientos.
    kurtosis = np.random.normal(3.0, 0.1, total_samples)

    # Temperatura: Influenciada por carga y fricción.
    temperature = np.random.normal(45.0, 2.0, total_samples)

    # Inyectar anomalías aleatorias para que el modelo tenga qué detectar
    anomaly_indices = np.random.choice(range(total_samples), size=int(total_samples * 0.01), replace=False)
    for idx in anomaly_indices:
        vibration_rms[idx] *= np.random.uniform(2.5, 4.0)
        kurtosis[idx] += np.random.uniform(2.0, 5.0)
        temperature[idx] += np.random.uniform(10.0, 20.0)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "vibration_rms": vibration_rms,
        "kurtosis": kurtosis,
        "temperature": temperature,
        "asset_id": "MOTOR_PROC_01"
    })

    return df

def main():
    # Diseño de CLI
    parser = argparse.ArgumentParser(description="Smart-Maintenance Pro: Colector de datos")
    parser.add_argument("--config", type=str, default="data/sensors.json", help="Ruta al config de sensores")
    parser.add_argument("--out", type=str, required=True, help="Ruta de salida del CSV de telemetría")
    parser.add_argument("--hours", type=int, default=24, help="Horas de simulación")
    parser.add_argument("--interval", type=int, default=15, help="Intervalo entre muestras en segundos")

    args = parser.parse_args()

    print(f"[*] Iniciando recolección de datos por {args.hours} horas...")

    # Generación de datos
    df = simulate_telemetry(args.hours, args.interval)

    # Asegurar que el directorio de salida existe
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Persistencia en CSV para entrenamiento e histórico
    df.to_csv(args.out, index=False)

    print(f"[+] Archivo generado exitosamente en: {args.out}")
    print(f"[+] Total de registros: {len(df)}")

if __name__ == "__main__":
    main()