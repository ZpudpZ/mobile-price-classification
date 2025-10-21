# entrenamiento.py
# OBJETIVO: Entrenar un modelo que prediga precios de celulares

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

print("🎯 COMIENZA EL ENTRENAMIENTO DEL MODELO")
print("=" * 50)

try:
    # 1. CARGAR DATOS DESDE EL ARCHIVO CSV
    print("Paso 1: Cargando datos de entrenamiento...")
    df = pd.read_csv('data/train.csv')
    print(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")

    # 2. LIMPIAR NOMBRES DE COLUMNAS
    print("Paso 2: Limpiando nombres de columnas...")
    columnas_originales = df.columns.tolist()
    print(f"Columnas originales: {columnas_originales}")

    df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
    print(f"Columnas limpiadas: {df.columns.tolist()}")

    # 3. SEPARAR EN CARACTERÍSTICAS (X) Y OBJETIVO (y)
    print("Paso 3: Separando características y objetivo...")
    X = df.drop('price_range', axis=1)
    y = df['price_range']

    print(f"Características (X): {X.shape[1]} columnas")
    print(f"Objetivo (y): {y.nunique()} categorías de precio")
    print(f"Categorías: {sorted(y.unique())}")

    # 4. DIVIDIR DATOS: 80% para entrenar, 20% para probar
    print("Paso 4: Dividiendo datos en entrenamiento y prueba...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Datos de entrenamiento: {X_train.shape[0]} celulares")
    print(f"Datos de prueba: {X_test.shape[0]} celulares")

    # 5. NORMALIZAR DATOS (escalar)
    print("Paso 5: Normalizando datos...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Datos normalizados")

    # 6. ENTRENAR MODELO DE RANDOM FOREST
    print("Paso 6: Entrenando modelo Random Forest...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    print("Modelo entrenado")

    # 7. EVALUAR QUÉ TAN BUENO ES EL MODELO
    print("Paso 7: Evaluando modelo...")
    accuracy = model.score(X_test_scaled, y_test)
    print(f"   🏆 Precisión del modelo: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    # Predecir algunos ejemplos
    y_pred = model.predict(X_test_scaled)
    print(f"Ejemplo de predicciones: {y_pred[:10]}")
    print(f"Valores reales: {y_test.values[:10]}")

    # 8. GUARDAR MODELO PARA USAR DESPUÉS
    print("Paso 8: Guardando modelo...")
    os.makedirs('model', exist_ok=True)

    joblib.dump(model, 'model/modelo_clasificacion_celulares.pkl')
    joblib.dump(scaler, 'model/scaler_celulares.pkl')

    feature_names = list(X.columns)
    joblib.dump(feature_names, 'model/feature_names.pkl')

    print("MODELO GUARDADO EXITOSAMENTE!")
    print("=" * 50)
    print(f"Modelo: model/modelo_clasificacion_celulares.pkl")
    print(f"Escalador: model/scaler_celulares.pkl")
    print(f"Características: {len(feature_names)} columnas")
    print(f"Características usadas: {feature_names}")

except Exception as e:
    print(f"ERROR: {e}")