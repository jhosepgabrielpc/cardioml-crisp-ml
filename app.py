import os
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Rutas absolutas seguras (funciona igual en Windows local y en Linux/Render)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_MODELO = os.path.join(BASE_DIR, "model", "modelo_cardio.joblib")
RUTA_METRICAS = os.path.join(BASE_DIR, "model", "metricas.json")

# Cargar el modelo entrenado y las métricas al iniciar el servidor
modelo = joblib.load(RUTA_MODELO)
with open(RUTA_METRICAS, "r", encoding="utf-8") as f:
    metricas = json.load(f)

COLUMNAS_ENTRADA = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]


def generar_recomendacion(probabilidad: float) -> dict:
    """Traduce la probabilidad del modelo en una acción médica concreta."""
    if probabilidad >= 70.0:
        return {
            "nivel": "Riesgo Alto",
            "color": "red",
            "accion": "Derivación PRIORITARIA a evaluación cardiológica especializada",
            "detalle": (
                "El perfil clínico presenta una probabilidad elevada de enfermedad cardíaca. "
                "Se recomienda agendar valoración cardiológica urgente, realizar electrocardiograma "
                "de 12 derivaciones y seguimiento clínico inmediato."
            )
        }
    elif probabilidad >= 30.0:
        return {
            "nivel": "Riesgo Moderado",
            "color": "amber",
            "accion": "Derivación programada a cardiología (2 a 4 semanas)",
            "detalle": (
                "El paciente muestra factores de riesgo intermedios. Se recomienda consulta "
                "cardiológica programada, prueba de esfuerzo, control de perfil lipídico y "
                "monitoreo periódico de presión arterial."
            )
        }
    else:
        return {
            "nivel": "Riesgo Bajo",
            "color": "emerald",
            "accion": "Control preventivo de rutina en medicina general",
            "detalle": (
                "No se requiere derivación prioritaria a cardiología en este momento. "
                "Se recomienda control anual preventivo y mantener hábitos cardiovasculares saludables."
            )
        }


@app.route("/")
def index():
    return render_template("index.html", metricas=metricas)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        datos = request.get_json(force=True)

        # Validar que lleguen todas las variables y convertirlas a número
        fila = {}
        for col in COLUMNAS_ENTRADA:
            if col not in datos or datos[col] == "":
                return jsonify({"error": f"Falta el campo obligatorio: {col}"}), 400
            fila[col] = float(datos[col])

        # Crear DataFrame con el mismo orden de columnas del entrenamiento
        df_entrada = pd.DataFrame([fila], columns=COLUMNAS_ENTRADA)

        # Predicción real del modelo
        probabilidad = float(modelo.predict_proba(df_entrada)[0][1]) * 100.0
        clase = int(modelo.predict(df_entrada)[0])
        recomendacion = generar_recomendacion(probabilidad)

        return jsonify({
            "probabilidad": round(probabilidad, 2),
            "clase": clase,
            "etiqueta_clase": "Con riesgo cardíaco (1)" if clase == 1 else "Sin riesgo cardíaco (0)",
            "nivel": recomendacion["nivel"],
            "color": recomendacion["color"],
            "accion": recomendacion["accion"],
            "detalle": recomendacion["detalle"]
        })

    except ValueError:
        return jsonify({"error": "Todos los campos deben contener valores numéricos válidos."}), 400
    except Exception as e:
        return jsonify({"error": f"Error interno al procesar la predicción: {str(e)}"}), 500


if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=puerto, debug=True)
