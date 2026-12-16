# Сборка кастомного образа и smoke-тест (локально в Docker)

## Итоговый подход

- Seldon Core **v1**, `graph.implementation: MLFLOW_SERVER`, `transport: rest`.
- `modelUri` = `s3://<bucket>/mlflow/7/<run-id>/artifacts/pyfunc`
  (в S3 ничего не копируем; путь указываем Селдону; оператор качает его в `/mnt/models`).
- Образ: кастомный `mlflowserver` на базе `seldonio/mlflowserver:1.18.0` с
  окружением conda `mlflow` (Python 3.10.11) и пакетами:
  `seldon-core==1.18.2`, `mlflow==2.21.0`, `cloudpickle==2.2.1`,
  `defusedxml==0.7.1`, `numpy==1.24.4`, `onnxruntime==1.23.2`,
  `opencv-python-headless==4.11.0.86`, `pillow==10.4.0`, `cryptography==41.0.7`.

## Артефакты в репозитории

```
docker-inference-example/seldon-core-v1-custom-docker-images-default-predict-4-gpn-yolov8n/
├── mlflowserver/
│   ├── Dockerfile           # сборка образа (см. прототип во втором каталоге)
│   ├── MLFlowServer.py      # ПАТЧЕННЫЙ сервер (нормализация входа в BGR uint8)
│   ├── run                  # s2i run (активирует conda-env mlflow, стартует microservice)
│   ├── conda.yaml           # зависимости модели (документарно; env создаётся при сборке)
│   ├── conda_env_create.py  # no-op (runtime-создание окружения отключено)
│   ├── usvc_requirements.txt
│   └── README.MD
└── smoke_test.py            # локальная проверка загрузки+инференса
yolomodel/                   # Helm-чарт (Chart.yaml, values.yaml, values-dev.yaml, templates/)
```

Сборка:

```console
cd docker-inference-example/seldon-core-v1-custom-docker-images-default-predict-4-gpn-yolov8n/mlflowserver
docker build -t mlflowserver-yolov8n:test03 .
```

## Ключевая находка (проблема и решение)

Штатный `MLFlowServer` (v1.18) **не работает** с image-моделью «из коробки»:

1. `MLFLOW_SERVER.predict` кормит pyfunc значением `data.ndarray`. Seldon декодирует
   JSON-числа в `np.array(...)` → dtype **int64**. Pyfunc-обёртка `YOLOOnnxModel`
   вызывает `cv2.cvtColor`, который требует **uint8** →
   `error (-2) ... depth is 4 (CV_32S)`.
2. `binData`/`strData` штатный сервер отдаёт как `bytes`/`str`, а обёртка их не
   декодирует.

Решение — **патченный `MLFlowServer.py`**: перед вызовом модели приводит вход к
BGR-uint8 (`_decode_image`/`_normalize_input`): поддержаны `ndarray` (HWC/CHW,
int/float → uint8, gray/4-канальные), `bytes` (imdecode), `str` (base64 или путь),
`PIL.Image`, а также списки (батч). Для табличных моделей остаётся штатный образ.

## Результаты smoke-теста (Docker, CPU, образ тег `test03`)

### Пакеты в образе
```
cv2 4.11.0 | ort 1.23.2 | np 1.24.4 | mlflow 2.21.0 | seldon 1.18.2 | PIL ok
```

### Прямая загрузка/инференс (smoke_test.py внутри образа)
```
LOAD OK in 1.1s (ready=True)
image shape: (640, 640, 3)
PREDICT OK in 0.1s   total boxes: 0   # случайный шум -> 0 детекций, ожидаемо
```

### Полный Seldon-сервер (gunicorn, порт 9000), образ тег `test03` (с патчем)
```
GET /health/ping   -> pong
GET /health/status -> {"strData": "not implemented - assuming healthy"}

POST /predict  {"data": {"ndarray": <img HWC .tolist()>}}  -> HTTP 200
   {"data": {"names": [], "ndarray": [[]]}, ...}   # 0 боксов на шуме
POST /predict  {"binData": "<base64 jpg>"}                 -> HTTP 200
   {"data": {"names": [], "tensor": {"shape": [1,0], "values": []}}, ...}
```

### Формат ответа при наличии детекций (проверено с пониженным conf)
Модель с `conf=0.001` на том же снимке вернула **355 боксов** (`binData`) и
**343 бокса** (`data.ndarray`, int64), оба запроса → **HTTP 200**:
```
{"data": {"ndarray": [[
  {"class": "mrz_line1", "confidence": 0.0113, "x1": 29.9, "x2": 640.0, "y1": 62.0, "y2": 101.2},
  ...  # каждый элемент — dict
]]}}
```
Т.е. ответ — `data.ndarray` = `[ [ {class, confidence, x1, x2, y1, y2}, ... ] ]`
(батч из одного изображения). Значения координат — в пикселях оригинала.


> Для штатного сервера (`seldonio/mlflowserver`, без патча) тот же запрос
> `data.ndarray` давал **HTTP 500** (`cv2 ... depth is 4 (CV_32S)`). Патч устраняет это.


## До/после

| Запрос | Штатный `MLFlowServer` | Патченный (наш) |
|---|---|---|
| `data.ndarray` (int64) | HTTP 500 (cv2 depth error) | HTTP 200, боксы |
| `binData` (base64) | не декодируется | HTTP 200, боксы |
| health `/health/ping` | pong | pong |


## Как воспроизвести локально

```console
# 1) образ
docker build -t mlflowserver-yolov8n:test03 <путь>/mlflowserver

# 2) запуск как в Seldon (модель монтируем вместо rclone-загрузки)
docker run -d --name yolo-seldon-smoke --user root -p 19000:9000 \
  --env-file /tmp/seldon_env.txt \
  -v "$PWD/artifacts/artifacts/pyfunc:/mnt/models:ro" \
  mlflowserver-yolov8n:test03

# 3) проверка
curl http://localhost:19000/health/ping
curl -X POST http://localhost:19000/predict \
  -H 'Content-Type: application/json' --data @/tmp/request.json
#   request.json: {"data": {"ndarray": <изображение HWC .tolist()>}}
```
## Проверка в кластере (production endpoint)

Готовый Seldon-деплоймент:

```
POST https://<platform-host>/seldon/<namespace>/yolomodel-<release>-inference/api/v1.0/predictions
```

- namespace `<namespace>`, релиз `yolomodel-<release>` (авторизация отключена);
- в ответе `meta.requestPath.model` подтверждает наш образ:
  `registry.example.com/test-images/mlflowserver-yolov8n:test03`;
- оба формата входа работают: `{"binData": "<base64>"}` и `{"data": {"ndarray": ...}}`.

### Реальный паспорт (JPEG 640×640) → HTTP 200, детекции

```
{"data": {"names": ["t:0", ...], "ndarray": [[
  {"class": "photo",     "confidence": 0.9621, "x1": 31.3,  "y1": 110.7, "x2": 201.8, "y2": 416.0},
  {"class": "face",      "confidence": 0.9313, "x1": 68.9,  "y1": 175.0, "x2": 156.0, "y2": 347.7},
  {"class": "mrz_line1", "confidence": 0.8389, "x1": 33.8,  "y1": 551.8, "x2": 635.5, "y2": 572.3},
  {"class": "mrz_line0", "confidence": 0.6586, "x1": 47.6,  "y1": 502.1, "x2": 516.7, "y2": 521.7},
  {"class": "height",    "confidence": 0.6560, "x1": 454.9, "y1": 245.3, "x2": 467.1, "y2": 264.7},
  {"class": "authority", "confidence": 0.5928, "x1": 273.1, "y1": 290.9, "x2": 467.3, "y2": 310.7},
  {"class": "number",    "confidence": 0.2584, "x1": 468.2, "y1": 59.3,  "x2": 583.3, "y2": 77.5}
]]}}
```

На синтетическом шуме боксов 0 (ожидаемо, при `conf=0.25`).

### Пример запроса

```console
curl -X POST \
  'https://<platform-host>/seldon/<namespace>/yolomodel-<release>-inference/api/v1.0/predictions' \
  -H 'content-type: application/json' \
  --data-binary '{"binData": "<base64 изображения>"}'
```

