# IMAGEN BASE
FROM python:3.13-slim-bookworm

# INFORMACION DEL MANTENEDOR
LABEL maintainer="x3wilder@gmail.com"
LABEL description="API de clasificacion de precios de celulares"

# VARIABLES DE ENTORNO
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# DIRECTORIO DE TRABAJO
WORKDIR /app

# COPIAR ARCHIVOS NECESARIOS
COPY requirements.txt .
COPY data/train.csv data/train.csv

# INSTALAR DEPENDENCIAS
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc \
    && pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y build-essential gcc \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# COPIAR EL RESTO DEL CODIGO
COPY . .

# CREAR CARPETAS NECESARIAS
RUN mkdir -p model data

# ENTRENAR EL MODELO
RUN python entrenamiento.py

# VERIFICAR ARCHIVOS DEL MODELO
RUN echo "Verificando archivos del modelo..." && \
    ls -la model/ && \
    echo "Verificando que el modelo se puede cargar..." && \
    python -c "import joblib; print('Modelo cargado correctamente')"

# EXPONER PUERTO
EXPOSE 5000

# COMANDO DE EJECUCION
CMD ["python", "app/api.py"]