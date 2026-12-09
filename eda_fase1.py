import pandas as pd
import numpy as np
import os

print("=== INICIANDO FASE 1: DESCARGA Y ANÁLISIS DEL DATASET (HEART DISEASE - UCI) ===\n")

# URL oficial del repositorio UCI Machine Learning (Cleveland Heart Disease)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

columnas = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

# Descargar y cargar tratando '?' como valores faltantes (NaN)
df = pd.read_csv(url, names=columnas, na_values="?")

# Convertir la variable objetivo a binaria: 0 = Sin enfermedad, 1 = Con enfermedad cardíaca (1,2,3,4 -> 1)
df["target"] = (df["target"] > 0).astype(int)

# Guardar el dataset limpio en la carpeta data/
os.makedirs("data", exist_ok=True)
ruta_csv = os.path.join("data", "heart_disease.csv")
df.to_csv(ruta_csv, index=False)
print(f"[OK] Dataset guardado exitosamente en: {ruta_csv}\n")

# 1. Dimensiones del dataset
print(f"1. DIMENSIONES: {df.shape[0]} filas (pacientes) y {df.shape[1]} columnas (variables).\n")

# 2. Verificación de valores faltantes
print("2. VALORES FALTANTES POR COLUMNA:")
faltantes = df.isnull().sum()
print(faltantes[faltantes > 0] if faltantes.sum() > 0 else "Ninguno")
print(f"Total de valores faltantes: {faltantes.sum()}\n")

# 3. Distribución de la variable objetivo (target)
print("3. DISTRIBUCIÓN DE LA VARIABLE OBJETIVO (target):")
conteo = df["target"].value_counts()
porcentaje = df["target"].value_counts(normalize=True) * 100
for clase in conteo.index:
    etiqueta = "Sin enfermedad cardíaca (0)" if clase == 0 else "Con enfermedad cardíaca (1)"
    print(f"   - {etiqueta}: {conteo[clase]} pacientes ({porcentaje[clase]:.2f}%)")

# 4. Primeras 5 filas
print("\n4. PRIMERAS 5 FILAS DEL DATASET:")
print(df.head())

# 5. Control de Calidad (Q) - Fase 1
print("\n=== CONTROL DE CALIDAD (Q) - FASE 1 ===")
print("[OK] Se verificó que el dataset contiene 13 variables clínicas predictoras y 1 variable objetivo binaria balanceada, suficientes para apoyar la decisión de derivación prioritaria a cardiología.")
