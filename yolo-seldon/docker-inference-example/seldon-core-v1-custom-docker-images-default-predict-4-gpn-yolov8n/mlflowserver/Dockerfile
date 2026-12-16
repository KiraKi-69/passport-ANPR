FROM seldonio/mlflowserver:1.18.0

ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

# Все операции сборки выполняем от root, в конце возвращаем непривилегированного пользователя
USER root

COPY conda.yaml /tmp/conda.yaml
COPY conda_env_create.py /microservice/conda_env_create.py
COPY run /s2i/bin/run
COPY usvc_requirements.txt /microservice/requirements.txt
# Кастомный MLFlowServer с нормализацией изображений (ndarray/bytes/base64/путь -> BGR uint8)
COPY MLFlowServer.py /microservice/MLFlowServer.py

# Окружение с зависимостями модели создаётся на ЭТАПЕ СБОРКИ (runtime-создание из conda.yaml отключено).
# Версии подобраны под MLflow pyfunc-модель YOLOv8n (см. artifacts/artifacts/pyfunc/requirements.txt).
RUN conda create -n mlflow python=3.10.11 -y

# Базовые сборочные утилиты
RUN conda run -n mlflow pip install "setuptools>=69.0.0,<81" wheel

# seldon-core ставим первым (он строг к версиям зависимостей)
RUN conda run -n mlflow pip install seldon-core==1.18.2

# MLflow и базовые зависимости MLFlowServer / pyfunc-модели
RUN conda run -n mlflow pip install mlflow==2.21.0 cloudpickle==2.2.1 defusedxml==0.7.1 \
        pandas==2.2.3 requests==2.31.0 pyyaml==6.0.1

# numpy фиксируем под seldon-core и модель
RUN conda run -n mlflow pip install numpy==1.24.4 --force-reinstall

# CPU-инференс YOLOv8: ONNXRuntime + OpenCV (headless, без libGL) + Pillow
RUN conda run -n mlflow pip install onnxruntime==1.23.2 opencv-python-headless==4.11.0.86 pillow==10.4.0

# cryptography совместимая с seldon-core
RUN conda run -n mlflow pip install cryptography==41.0.7 --force-reinstall

# Делаем MLFlowServer.py импортируемым из site-packages нового окружения
RUN cp /microservice/MLFlowServer.py /opt/conda/envs/mlflow/lib/python3.10/site-packages/MLFlowServer.py

RUN chmod 777 -R /s2i/bin/run && chmod 777 -R /.cache/ 2>/dev/null || true
# mlflow tracing может пытаться писать в ./mlruns относительно CWD (/microservice)
RUN mkdir -p /microservice/mlruns && chmod 777 /microservice/mlruns

USER 8888
