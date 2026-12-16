# YOLOv8 → Seldon Core v1: контекст и находки

> Папка `docs/` создана для сохранения контекста на случай сбоя сессии и для
> будущих задач. Все выводы получены ТОЛЬКО из содержимого каталога
> `/home/palkan/git/dognauts/demo/passport-ANPR/yolo-seldon` (артефакты, чарты
> `modelm2` и прототип образа `docker-inference-example/Seldon-прототип кастомного mlflowserver`,
> ноутбук) и из публичных исходников Seldon Core v1 / MLflow (см. `40-sources.md`).
> За пределы указанной папки не выходили.

## Цель

Развернуть YOLOv8-модель распознавания паспортных полей (IDD/passport) в
**Seldon Core v1** (`machinelearning.seldon.io/v1alpha2`) по образцу чарта
`modelm2` (там деплоится MLflow-модель через `MLFLOW_SERVER`).

## Что лежит в репозитории

```
yolo-seldon/
├── artifacts/artifacts/          # как выглядит "папка артефактов" в S3
│   ├── onnx/                     # MLflow-модель flavor=onnx (+ external data!)
│   ├── pyfunc/                   # MLflow-модель flavor=python_function (YOLOOnnxModel)
│   ├── weights/best.pt
│   ├── train/ val/ test/         # картинки метрик
├── modelm2/                      # чарт-шаблон деплоя (MLFLOW_SERVER) — образец
├── docker-inference-example/     # прототип кастомного образа + наш образ
│   ├── seldon-core-v1-custom-docker-images-default-predict-4-gpn-mlflowserver/  # прототип
│   └── seldon-core-v1-custom-docker-images-default-predict-4-gpn-yolov8n/       # НАШ образ
├── yolomodel/                    # НАШ Helm-чарт
├── train_yolov8_v2.ipynb         # ноутбук обучения/экспорта/регистрации
└── docs/                         # этот каталог
```

Подробности — в `10-artifacts.md`, `20-chart-modelm2.md`, `30-notebook.md`,
`70-build-and-smoke-test.md`.

## Принятый подход

- **`MLFLOW_SERVER` + MLflow pyfunc-модель** из S3:
  `modelUri = s3://<bucket>/mlflow/7/<run-id>/artifacts/pyfunc`.
  В S3 ничего не копируем — путь указываем Селдону; оператор сам качает его
  rclone-инит-контейнером в `/mnt/models`.
- **Кастомный образ** `mlflowserver` (по образцу прототипа
  Seldon-прототипа кастомного `mlflowserver`): база `seldonio/mlflowserver:1.18.0`, conda-env `mlflow`
  (Python 3.10.11) создаётся **при сборке**, runtime-создание отключено.
  Добавлены `onnxruntime`, `opencv-python-headless`, `pillow`, `defusedxml`.
- **CPU-инференс** (без CUDA).

## Ключевая проблема и её решение

Штатный `MLFlowServer` (v1.18) **не работает** с image-моделью «из коробки»:
`data.ndarray` из JSON декодируется в массив **int64**, а pyfunc-обёртка
`YOLOOnnxModel` вызывает `cv2.cvtColor`, требующий **uint8** →
`OpenCV error (-2) ... depth is 4 (CV_32S)` (воспроизведено локально: `/predict`
→ HTTP 500).

Решение: в образ положен **патченный `MLFlowServer.py`**, который нормализует
любой вход Seldon (`ndarray` HWC/CHW int/float, `bytes`, `str` base64/путь,
`PIL.Image`, список-батч) в **BGR-uint8** изображение перед вызовом модели.

## Статус

- Helm-чарт `yolomodel/` — создан, `helm lint`/`helm template` проходят.
- Образ `mlflowserver-yolov8n:test03` — собран и **запушен** в
  `registry.example.com/test-images/mlflowserver-yolov8n:test03`.
- **Задеплоено в Seldon v1** и проверено в кластере:
  `POST .../seldon/<namespace>/yolomodel-<release>-inference/api/v1.0/predictions`
  → HTTP 200, реальные боксы на паспорте (см. `70-build-and-smoke-test.md`).
  Namespace `<namespace>`.


## Быстрые факты о модели

- YOLOv8n, `detect`, 25 классов полей паспорта; ONNX `opset=12`, `imgsz=640`,
  вход `images`, выход `output0` (`(1, 29, 8400)`); `conf=0.25`, `iou=0.45`.
- Формат ответа обёртки: список (батч) списков боксов
  `{class, confidence, x1, y1, x2, y2}` (пиксели оригинала).
