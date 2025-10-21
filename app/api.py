# app/api.py
# API de clasificacion de precios de celulares

import os
from flask import Flask, request, jsonify
import joblib
import numpy as np

print("INICIANDO API DE PREDICCION DE PRECIOS")
print("=" * 50)

app = Flask(__name__)

print("Cargando modelo entrenado...")


def encontrar_ruta_modelo():
    """Encuentra la ruta correcta del modelo segun el entorno"""
    # Lista de rutas posibles en orden de prioridad
    rutas_posibles = [
        'model/modelo_clasificacion_celulares.pkl',  # Local desarrollo
        '../model/modelo_clasificacion_celulares.pkl',  # Local alternativo
        '/app/model/modelo_clasificacion_celulares.pkl',  # Docker
        './model/modelo_clasificacion_celulares.pkl'  # Current directory
    ]

    for ruta in rutas_posibles:
        if os.path.exists(ruta):
            print(f"Modelo encontrado en: {ruta}")
            return ruta

    # Si no encuentra en ninguna ruta
    rutas_buscadas = "\n".join(rutas_posibles)
    raise FileNotFoundError(f"No se encontro el modelo en ninguna de las rutas:\n{rutas_buscadas}")


try:
    # Encontrar la ruta correcta del modelo
    ruta_modelo = encontrar_ruta_modelo()
    directorio_base = os.path.dirname(ruta_modelo)

    # Cargar todos los archivos desde el mismo directorio
    model = joblib.load(ruta_modelo)
    scaler = joblib.load(os.path.join(directorio_base, 'scaler_celulares.pkl'))
    feature_names = joblib.load(os.path.join(directorio_base, 'feature_names.pkl'))

    print("Modelo y archivos cargados correctamente")
    print(f"Caracteristicas esperadas: {len(feature_names)}")
    print(f"Directorio del modelo: {directorio_base}")

except Exception as e:
    print(f"ERROR cargando el modelo: {e}")
    print("Soluciones:")
    print("1. Ejecuta: python entrenamiento.py")
    print("2. Verifica que los archivos .pkl existen en la carpeta model/")
    exit(1)


@app.route('/')
def home():
    return jsonify({
        "mensaje": "Bienvenido a la API de Clasificacion de Precios de Celulares",
        "version": "1.0",
        "uso": "Envia una peticion POST a /predict con las caracteristicas del celular",
        "endpoints": {
            "GET /": "Esta pagina de informacion",
            "GET /health": "Verificar que el servicio esta funcionando",
            "POST /predict": "Predecir el rango de precio de un celular"
        }
    })


@app.route('/health')
def health():
    return jsonify({
        "estado": "saludable",
        "modelo_cargado": True,
        "total_caracteristicas": len(feature_names),
        "mensaje": "Servicio funcionando correctamente"
    })


@app.route('/predict', methods=['POST'])
def predict():
    print("Recibiendo solicitud de prediccion...")

    try:
        # Paso 1: Obtener datos del usuario
        data = request.get_json()

        if not data:
            return jsonify({
                "error": "No se recibieron datos JSON",
                "ayuda": "Envia un JSON con las caracteristicas del celular"
            }), 400

        print(f"Datos recibidos: {len(data)} caracteristicas")

        # Paso 2: Verificar caracteristicas
        caracteristicas_recibidas = set(data.keys())
        caracteristicas_esperadas = set(feature_names)
        caracteristicas_faltantes = caracteristicas_esperadas - caracteristicas_recibidas

        if caracteristicas_faltantes:
            return jsonify({
                "error": f"Faltan {len(caracteristicas_faltantes)} caracteristicas",
                "faltantes": list(caracteristicas_faltantes),
                "caracteristicas_requeridas": feature_names
            }), 400

        print("Todas las caracteristicas presentes")

        # Paso 3: Preparar datos en orden correcto
        input_data = []
        for feature in feature_names:
            input_data.append(data[feature])

        print("Datos preparados en orden correcto")

        # Paso 4: Normalizar datos
        input_scaled = scaler.transform([input_data])
        print("Datos normalizados")

        # Paso 5: Hacer prediccion
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]

        print(f"Prediccion: {prediction}")

        # Paso 6: Preparar respuesta
        rangos_precio = {
            0: "Bajo (0-5,000)",
            1: "Medio (5,000-15,000)",
            2: "Alto (15,000-30,000)",
            3: "Premium (30,000+)"
        }

        respuesta = {
            "prediccion": int(prediction),
            "rango_precio": rangos_precio[prediction],
            "probabilidades": {
                "bajo": round(float(probabilities[0]), 4),
                "medio": round(float(probabilities[1]), 4),
                "alto": round(float(probabilities[2]), 4),
                "premium": round(float(probabilities[3]), 4)
            },
            "estado": "exito",
            "caracteristicas_usadas": len(feature_names)
        }

        print("Prediccion completada exitosamente")
        return jsonify(respuesta)

    except Exception as e:
        error_msg = f"Error en la prediccion: {str(e)}"
        print(f"ERROR: {error_msg}")
        return jsonify({
            "error": error_msg,
            "ayuda": "Asegurate de enviar un JSON valido con todas las caracteristicas"
        }), 500


if __name__ == '__main__':
    print("\nSERVIDOR LISTO PARA INICIAR")
    print("=" * 50)
    print("URL local: http://localhost:5000")
    print("Health check: http://localhost:5000/health")
    print("Para predecir: POST http://localhost:5000/predict")
    print("Presiona Ctrl+C para detener el servidor")
    print("=" * 50)

    app.run(host='0.0.0.0', port=5000, debug=False)