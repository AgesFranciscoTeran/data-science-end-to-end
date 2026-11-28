# La imagen del servicio de fallas de SSD. Se construye desde psets/proyecto/,
# porque necesita modelado/ (las features) ademas de servicio/. Antes de
# construirla, exporta el modelo: python servicio/exportar_modelo.py
#
#     docker build -f servicio/Dockerfile -t servicio-ssd .
#     docker run -p 8000:8000 servicio-ssd
FROM python:3.11-slim
WORKDIR /app
COPY servicio/requirements.txt servicio/requirements.txt
RUN pip install --no-cache-dir -r servicio/requirements.txt
COPY modelado/pipeline_proyecto.py modelado/
# El monitor de deriva y su referencia (monitoreo/simular_deriva.py).
COPY monitoreo/deriva.py monitoreo/referencia_deriva.json monitoreo/
# El modelo y el numero de su version van dentro de la imagen: el contenedor
# no necesita llegar al servidor de MLflow.
COPY servicio/api.py servicio/modelo.joblib servicio/modelo.json servicio/modelo_version.txt servicio/
EXPOSE 8000

CMD ["uvicorn", "servicio.api:app", "--host", "0.0.0.0", "--port", "8000"]
