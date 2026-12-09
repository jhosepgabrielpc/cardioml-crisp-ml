import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Evita abrir ventanas emergentes al guardar gráficos
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

print("=================================================================")
print("   INICIANDO ETAPA 2: FASES 2, 3 Y 4 DE CRISP-ML(Q)")
print("=================================================================\n")

# -----------------------------------------------------------------
# FASE 2: PREPARACIÓN DE LOS DATOS
# -----------------------------------------------------------------
ruta_datos = os.path.join("data", "heart_disease.csv")
df = pd.read_csv(ruta_datos)

# Separar variables predictoras (X) y variable objetivo (y)
X = df.drop(columns=["target"])
y = df["target"]

# Definir columnas por tipo
cols_numericas = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
cols_categoricas = ["cp", "restecg", "slope", "thal"]
cols_binarias = ["sex", "fbs", "exang"]

# División estratificada: 80% entrenamiento, 20% prueba (random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Pipelines de transformación (se ajustan SOLO con X_train para evitar data leakage)
transformador_numerico = Pipeline(steps=[
    ("imputador", SimpleImputer(strategy="median")),
    ("escalador", StandardScaler())
])

transformador_categorico = Pipeline(steps=[
    ("imputador", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

transformador_binario = Pipeline(steps=[
    ("imputador", SimpleImputer(strategy="most_frequent"))
])

preprocesador = ColumnTransformer(
    transformers=[
        ("num", transformador_numerico, cols_numericas),
        ("cat", transformador_categorico, cols_categoricas),
        ("bin", transformador_binario, cols_binarias)
    ]
)

# Control de Calidad (Q) - Fase 2
X_train_verif = preprocesador.fit_transform(X_train)
nulos_restantes = int(np.isnan(X_train_verif).sum())
target_en_X = "target" in X.columns

print("--- FASE 2: PREPARACIÓN DE LOS DATOS ---")
print(f"Conjunto de entrenamiento: {X_train.shape[0]} registros (80%)")
print(f"Conjunto de prueba:        {X_test.shape[0]} registros (20%)")
print(f"[CONTROL DE CALIDAD Q2] Valores faltantes tras preprocesamiento: {nulos_restantes}")
print(f"[CONTROL DE CALIDAD Q2] ¿Variable objetivo 'target' filtrada en X?: {target_en_X}\n")

# -----------------------------------------------------------------
# FASE 3: MODELADO (REGRESIÓN LOGÍSTICA)
# -----------------------------------------------------------------
modelo_pipeline = Pipeline(steps=[
    ("preprocesador", preprocesador),
    ("clasificador", LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=42
    ))
])

modelo_pipeline.fit(X_train, y_train)

print("--- FASE 3: MODELADO ---")
print("Algoritmo: Regresión Logística (LogisticRegression)")
print("Parámetros: C=1.0, solver='lbfgs', max_iter=1000, random_state=42")
print("[CONTROL DE CALIDAD Q3] Semilla aleatoria fijada (random_state=42) para reproducibilidad garantizada.\n")

# -----------------------------------------------------------------
# FASE 4: EVALUACIÓN EN DATOS DE PRUEBA (NO VISTOS)
# -----------------------------------------------------------------
y_pred = modelo_pipeline.predict(X_test)
y_prob = modelo_pipeline.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)

cumple_exito = (acc >= 0.80) and (rec >= 0.80)

print("--- FASE 4: EVALUACIÓN (CONJUNTO DE PRUEBA - 61 PACIENTES) ---")
print(f"Exactitud (Accuracy):      {acc * 100:.2f}%")
print(f"Sensibilidad (Recall):     {rec * 100:.2f}%")
print(f"Precisión (Precision):     {prec * 100:.2f}%")
print(f"F1-Score:                  {f1 * 100:.2f}%")
print(f"ROC-AUC:                   {auc * 100:.2f}%")
print(f"Matriz de Confusión:\n{cm}")
print(f"¿Cumple criterio de éxito (>= 80% Accuracy y >= 80% Recall)?: {'SÍ, CUMPLE' if cumple_exito else 'NO CUMPLE'}")
print("[CONTROL DE CALIDAD Q4] El modelo fue evaluado estrictamente con el 20% de datos separados antes del entrenamiento.\n")

# -----------------------------------------------------------------
# GENERAR Y GUARDAR GRÁFICO PROFESIONAL DE LA MATRIZ DE CONFUSIÓN
# -----------------------------------------------------------------
os.makedirs(os.path.join("static", "images"), exist_ok=True)
ruta_grafico = os.path.join("static", "images", "matriz_confusion.png")

plt.figure(figsize=(6.5, 5.2), dpi=300)
etiquetas_celdas = np.array([
    [f"Verdadero Negativo\n(VN)\n{cm[0,0]}", f"Falso Positivo\n(FP)\n{cm[0,1]}"],
    [f"Falso Negativo\n(FN)\n{cm[1,0]}", f"Verdadero Positivo\n(VP)\n{cm[1,1]}"]
])

sns.heatmap(
    cm,
    annot=etiquetas_celdas,
    fmt="",
    cmap="Blues",
    cbar=False,
    linewidths=1.5,
    linecolor="white",
    xticklabels=["Sin Riesgo (0)", "Con Riesgo (1)"],
    yticklabels=["Sin Riesgo (0)", "Con Riesgo (1)"],
    annot_kws={"size": 11, "weight": "bold"}
)

plt.title("Matriz de Confusión - Conjunto de Prueba (n = 61)", fontsize=13, fontweight="bold", pad=14)
plt.xlabel("Predicción del Modelo", fontsize=11, fontweight="bold", labelpad=10)
plt.ylabel("Diagnóstico Real", fontsize=11, fontweight="bold", labelpad=10)
plt.tight_layout()
plt.savefig(ruta_grafico, dpi=300)
plt.close()
print(f"[OK] Gráfico de Matriz de Confusión guardado en: {ruta_grafico}")

# -----------------------------------------------------------------
# GUARDAR MODELO ENTRENADO (.joblib) Y VERIFICAR 3 CASOS DE PRUEBA
# -----------------------------------------------------------------
os.makedirs("model", exist_ok=True)
ruta_modelo = os.path.join("model", "modelo_cardio.joblib")
joblib.dump(modelo_pipeline, ruta_modelo)
print(f"[OK] Modelo entrenado guardado en: {ruta_modelo}")

# 3 casos de prueba representativos (Bajo, Moderado y Alto riesgo)
casos_prueba = {
    "caso_bajo": {
        "nombre": "Caso 1: Riesgo Bajo",
        "descripcion": "Paciente joven (38 años), mujer, presión y colesterol normales, sin angina por ejercicio y buena frecuencia cardíaca máxima.",
        "datos": {
            "age": 38, "sex": 0, "cp": 2, "trestbps": 115, "chol": 190,
            "fbs": 0, "restecg": 0, "thalach": 175, "exang": 0,
            "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3
        }
    },
    "caso_moderado": {
        "nombre": "Caso 2: Riesgo Moderado",
        "descripcion": "Paciente de 56 años, hombre, colesterol y presión levemente elevados, dolor de pecho asintomático pero sin vasos obstruidos.",
        "datos": {
            "age": 56, "sex": 1, "cp": 4, "trestbps": 135, "chol": 240,
            "fbs": 0, "restecg": 0, "thalach": 150, "exang": 0,
            "oldpeak": 1.0, "slope": 2, "ca": 0, "thal": 3
        }
    },
    "caso_alto": {
        "nombre": "Caso 3: Riesgo Alto",
        "descripcion": "Paciente de 65 años, hombre, presión elevada, angina por ejercicio, depresión ST pronunciada, 2 vasos comprometidos y defecto reversible en talio.",
        "datos": {
            "age": 65, "sex": 1, "cp": 4, "trestbps": 160, "chol": 286,
            "fbs": 0, "restecg": 2, "thalach": 108, "exang": 1,
            "oldpeak": 2.6, "slope": 2, "ca": 2, "thal": 7
        }
    }
}

print("\n--- VERIFICACIÓN DE LOS 3 CASOS DE PRUEBA (ENTORNO DE ENTRENAMIENTO) ---")
for clave, info in casos_prueba.items():
    df_caso = pd.DataFrame([info["datos"]])
    prob = float(modelo_pipeline.predict_proba(df_caso)[0][1]) * 100
    clase = int(modelo_pipeline.predict(df_caso)[0])
    info["probabilidad_esperada"] = round(prob, 2)
    info["clase_esperada"] = clase
    print(f"  * {info['nombre']} -> Probabilidad: {prob:.2f}% | Clase predicha: {clase}")

# Guardar métricas y casos en JSON para que la web siempre muestre los valores reales exactos
resumen_metricas = {
    "accuracy": round(acc * 100, 2),
    "recall": round(rec * 100, 2),
    "precision": round(prec * 100, 2),
    "f1_score": round(f1 * 100, 2),
    "roc_auc": round(auc * 100, 2),
    "matriz_confusion": {
        "vn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "vp": int(cm[1, 1])
    },
    "cumple_criterio_exito": bool(cumple_exito),
    "total_filas": int(len(df)),
    "train_filas": int(len(X_train)),
    "test_filas": int(len(X_test)),
    "casos_prueba": casos_prueba
}

ruta_metricas = os.path.join("model", "metricas.json")
with open(ruta_metricas, "w", encoding="utf-8") as f:
    json.dump(resumen_metricas, f, indent=4, ensure_ascii=False)

print(f"\n[OK] Métricas y casos de prueba guardados en: {ruta_metricas}")
print("\n=== ¡ETAPA 2 COMPLETADA CON ÉXITO! ===")
