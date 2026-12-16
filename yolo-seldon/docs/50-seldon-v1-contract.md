# Seldon Core v1 — контракт, важный для деплоя

Всё ниже проверено по исходникам Seldon Core (ветка `master`) — конкретные файлы
в `40-sources.md`. Это нужно, чтобы корректно собрать кастомный сервер и чарт.

## 1. Python-обёртка (`seldon-core-microservice`)

Пакет `seldon-core`. Обёртка стартует как:

```bash
seldon-core-microservice <MODEL_NAME> --service-type MODEL
# дефолтные порты: REST 9000, gRPC 5000, metrics 6000
```

Правила (из `microservice.py`):
- CLI-аргумент `interface_name` = имя **модуля/класса** (например `Model`).
  Импорт: `importlib.import_module(name)`, затем `getattr(module, name)`.
  Поэтому файл должен называться как класс (`Model.py` → `class Model`).
- Класс инстанцируется как `user_class(**parameters)`, где `parameters` берутся из
  env `PREDICTIVE_UNIT_PARAMETERS` (JSON `[{"name":..,"value":..,"type":..}]`).
  Совпадающие kwarg-и конструктора получат значения.
- **`user_object.load()` вызывается автоматически** после создания объекта
  (`microservice.py`, строки ~373/486). Значит тяжёлый лоад (onnx-сессия) кладём
  в `load()`, а не в `__init__`.
- `sys.path.append(os.getcwd())` — модуль ищется в CWD образа.

### Сигнатуры методов (класс должен ими пользоваться)

Из `user_model.py` (`SeldonComponent`):
```python
def load(self): ...
def predict(self, X, names, meta=None) -> np.ndarray|list|dict|str|bytes|SeldonResponse
def health_status(self): ...            # GET /health/status
def metadata(self)/init_metadata(self)  # GET /metadata
def metrics(self) -> List[Dict]         # кастомные метрики
```
Вызов из `client_predict`:
```python
client_response = user_model.predict(features, feature_names, **kwargs)  # fallback на (features, feature_names)
```
`predict_raw(self, msg)` — если определён, вызывается первым и получает **сырой**
SeldonMessage (можно полностью контролировать ввод/вывод). При
`SeldonNotImplementedError` — фолбэк на `predict`.

### Как формируется запрос/ответ (REST, `utils.py`)

Входной JSON (SeldonMessage) разбирается `extract_request_parts_json`:
- `{"data": {"ndarray": [[...]]}}` → `np.array(ndarray)`;
- `{"data": {"tensor": {"values":[...], "shape":[...]}}}` → reshape;
- `{"jsonData": {...}}` → dict как есть;
- `{"strData": "..."}` → строка;
- `{"binData": "<base64>"}` → **bytes** (после base64-декодирования).

Ответ формируется `construct_response_json`:
- `dict` → `response["jsonData"] = dict`;
- `bytes` → `response["binData"] = base64(...)`;
- `str` → `response["strData"] = str`;
- `np.ndarray`/`list` → попадает в `data.ndarray`/`data.tensor`.
  **Важно:** возвращать «произвольную структуру» можно, только обернув её в
  `dict` (уйдёт в `jsonData`) — иначе нужен ndarray/list.

Health-эндпоинты (`wrapper.py`): `GET /health/ping` (пинг), `GET /health/status`
(вызывает `health_status()`/`predict`-независимо).

## 2. Механика оператора для контейнеров

Из `seldondeployment_controller.go` и `..._prepackaged_servers.go`:

- **Prepack-сервер** (есть `graph.implementation`, напр. `MLFLOW_SERVER`):
  оператор через `addModelDefaultServers`:
  - создаёт контейнер с образом из `predictor_servers` (образ можно переопределить
    своим через `componentSpec.containers`), либо `seldonio/mlflowserver`;
  - добавляет параметр `model_uri=/mnt/models` в `PREDICTIVE_UNIT_PARAMETERS`;
  - добавляет init-контейнер rclone-storage-initializer, качающий `modelUri` в
    `/mnt/models`;
  - MLFlowServer делает `mlflow.pyfunc.load_model(...)` → нужен conda из
    `conda.yaml` (в изолированном кластере медленно/ненадёжно) и pyfunc.

- **Кастомный (ручной) контейнер** в `componentSpec` БЕЗ `implementation`:
  - `createContainerService` вызывается для контейнеров, чьё имя совпадает с узлом
    графа; оператор добавляет порты (`http`, `grpc`) и probes (по
    `endpoint.type`/transport), lifecycle preStop.
  - добавляет env: `PREDICTIVE_UNIT_ID` (имя узла), `PREDICTIVE_UNIT_IMAGE`,
    `PREDICTOR_ID`, `PREDICTOR_LABELS`, `SELDON_DEPLOYMENT_ID`,
    `SELDON_EXECUTOR_ENABLED`, `*_HTTP_SERVICE_PORT`/`*_GRPC_SERVICE_PORT`.
  - **НЕ добавляет `MODEL_NAME`** — имя класса должно быть задано в самом образе
    (`ENV MODEL_NAME=Model` + `CMD seldon-core-microservice $MODEL_NAME --service-type MODEL`).
  - Если задан `graph.modelUri` → `addModelServersAndInitContainers` (ветка «не
    prepack») добавляет **тот же rclone init-контейнер**, качающий данные в
    `/mnt/models`. Т.е. кастомный сервер получит модель по пути `/mnt/models`.
  - `PREDICTIVE_UNIT_PARAMETERS` для кастомного контейнера автоматически НЕ
    наполняется `model_uri` (это только для prepack). Параметры нужно
    пробрасывать через `graph.parameters` (тогда попадут в
    `PREDICTIVE_UNIT_PARAMETERS`) — либо конфигурировать через env.

- Init-контейнер пишет в `/mnt/models` (константа `DefaultModelLocalMountPath`),
  монтируется в контейнер модели (volume `*-provision-location`).

## Практические следствия (для кастомного сервера, вариант B — НЕ выбран)

> Итоговый подход — `MLFLOW_SERVER` + pyfunc-модель (см. `60-plan-and-decisions.md`).
> Раздел ниже сохранён как справка по контракту на случай перехода на свой сервер.

1. Класс назвать `Model`, файл `Model.py`; образ: `ENV MODEL_NAME=Model`.
2. Модель (ONNX + meta) — либо скачивается rclone-ом в `/mnt/models` (через
   `graph.modelUri`), либо вшита в образ.
3. `load()` — открыть `onnxruntime.InferenceSession`, прочитать class-names.
4. `predict(X, names, meta)` — принять изображение (`binData`/`ndarray`), разобрать
   через `cv2.imdecode`, прогнать letterbox→onnx→NMS и вернуть dict/list.
5. Порт REST 9000 (дефолт), `graph.endpoint.type: rest`, `transport: rest`.

