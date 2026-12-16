# Кастомный образ mlflowserver для YOLOv8n (Seldon Core v1, MLFLOW_SERVER)

Собран по образцу прототипа
каталог-прототип (в репозиторий не входит)
для загрузки MLflow **pyfunc**-модели YOLOv8n (распознавание паспортных полей).

## Что отличается от прототипа

Образ добавляет зависимости, которые тянет pyfunc-обёртка `YOLOOnnxModel`
(см. `artifacts/artifacts/pyfunc/requirements.txt` и `docs/30-notebook.md`):

- `onnxruntime==1.23.2` (CPU-инференс ONNX);
- `opencv-python-headless==4.11.0.86` (letterbox, `cv2.dnn.NMSBoxes`, декодирование картинок);
- `defusedxml==0.7.1` (зависимость MLflow pyfunc);
- `mlflow==2.21.0`, `cloudpickle==2.2.1`, `numpy==1.24.4` — как в модели.

Окружение conda `mlflow` создаётся **на этапе сборки** (Python 3.10.11),
runtime-создание окружения из `conda.yaml` отключено (no-op `conda_env_create.py`) —
как в прототипе.

> Используется `opencv-python-headless`, чтобы не тянуть `libGL` в slim-базу.

## Сборка

```console
docker build -t mlflowserver-yolov8n:latest .
```

## Как это работает в Seldon

- `graph.implementation: MLFLOW_SERVER`, `modelUri: s3://.../artifacts/pyfunc`;
- оператор качает `modelUri` через rclone init-контейнер в `/mnt/models`;
- `MLFlowServer.load()` делает `mlflow.pyfunc.load_model()` этой папки;
- `predict` подаёт в pyfunc-обёртку `data.ndarray` (пиксели HWC/CHW) — обёртка
  принимает `np.ndarray`, гоняет letterbox→ONNX→NMS и отдаёт список боксов.
