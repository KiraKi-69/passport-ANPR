# docs — контекст по задаче «YOLOv8 в Seldon Core v1»

Каталог сохраняет накопленный контекст (на случай сбоя сессии и для будущих
задач). Всё выведено из содержимого каталога
`/home/palkan/git/dognauts/demo/passport-ANPR/yolo-seldon` и из публичных
исходников Seldon Core v1 / MLflow.

## Индекс

| Файл | О чём |
|---|---|
| `00-overview.md` | Краткая сводка: что в репозитории, подход, статус |
| `10-artifacts.md` | Разбор `artifacts/artifacts/`: onnx/pyfunc/weights, нюанс external-data ONNX, классы/параметры |
| `20-chart-modelm2.md` | Разбор Helm-чарта `modelm2` (как сейчас деплоят в Seldon v1) + таблица «что менять» |
| `30-notebook.md` | Ноутбук `train_yolov8_v2.ipynb`: обучение/экспорт/регистрация/инференс, исходник `YOLOOnnxModel` |
| `40-sources.md` | Источники (файлы Seldon Core) и ключевые выдержки кода |
| `50-seldon-v1-contract.md` | Контракт Python-обёртки и механика оператора Seldon v1 |
| `60-plan-and-decisions.md` | Принятые решения, план, открытые вопросы, риски |
| `70-build-and-smoke-test.md` | Сборка кастомного образа и результаты локального smoke-теста (Docker) |

## TL;DR

- Модель: **YOLOv8n** детекции 25 полей паспорта; ONNX `opset=12`, `imgsz=640`,
  `conf=0.25`, `iou=0.45`. Инференс — **CPU**.
- **Подход (финальный):** `MLFLOW_SERVER` + MLflow **pyfunc**-модель из S3
  `s3://<bucket>/mlflow/7/<run-id>/artifacts/pyfunc`.
  В S3 ничего не копируем — путь указываем в `modelUri`.
- **Образ:** кастомный `mlflowserver` (по образцу прототипа
  Seldon-прототипа кастомного `mlflowserver`) + `onnxruntime`, `opencv-python-headless`, `pillow`,
  `defusedxml`. Рантайм-создание conda-env отключено (env создаётся при сборке).
- **Важный нюанс:** штатный `MLFlowServer.predict` падает на `data.ndarray`
  (JSON → int64, а pyfunc-обёртка ждёт uint8) и не умеет bytes/base64. Поэтому в
  образ положен **патченный `MLFlowServer.py`** с нормализацией входа в BGR-uint8.
- **Артефакты:** Helm-чарт — `yolomodel/`; образ — `docker-inference-example/...gpn-yolov8n/`.
- Статус: образ собран и **проверен в Docker** (health + `/predict` ok), см.
  `70-build-and-smoke-test.md`.
