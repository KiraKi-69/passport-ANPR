# План, решения и открытые вопросы

## Принятые решения

| # | Решение | Обоснование |
|---|---|---|
| 1 | Seldon Core **v1** (`machinelearning.seldon.io/v1alpha2`), REST | как в `modelm2` |
| 2 | `implementation: MLFLOW_SERVER` + MLflow **pyfunc**-модель | подход пользователя; pyfunc-обёртка умеет ndarray |
| 3 | `modelUri = s3://<bucket>/mlflow/7/<run-id>/artifacts/pyfunc` (ничего не копируем) | пользователь указал путь; rclone-инит качает его в `/mnt/models` |
| 4 | Кастомный образ `mlflowserver` (по образцу прототипа Seldon-прототипа кастомного `mlflowserver`) | нужны `onnxruntime`+`opencv` для pyfunc-обёртки YOLO |
| 5 | Инференс **CPU** (`opencv-python-headless`, `onnxruntime` CPU) | указание пользователя |
| 6 | conda-env `mlflow` (Py 3.10.11) создаётся **при сборке**, runtime-создание отключено | как в прототипе; быстрый старт, без conda в рантайме |
| 7 | **Патч `MLFlowServer.py`**: нормализация входа в BGR-uint8 | штатный сервер падает на `data.ndarray` (int64 vs uint8) |

## Что сделано

1. Build-context образа:
   `docker-inference-example/seldon-core-v1-custom-docker-images-default-predict-4-gpn-yolov8n/`
   (`Dockerfile`, `MLFlowServer.py` (патч), `run`, `conda.yaml`,
   `conda_env_create.py`, `usvc_requirements.txt`, `README.MD`, `smoke_test.py`).
2. Helm-чарт `yolomodel/` (Chart.yaml, values.yaml, values-dev.yaml,
   templates/{seldon-deployment.yaml,_helpers.tpl}) — на базе `modelm2`.
3. Локальная проверка в Docker (пакеты, загрузка модели, инференс, health).

## Открытые вопросы / что уточнить

1. **Реестр образов**: имя/тег для push (`registry.example.com/test-images/...`?).
   В values сейчас `registry.example.com/test-images/mlflowserver-yolov8n:test03`.

2. **Namespace / secret / serviceAccount**: сейчас как в `modelm2`
   (`<namespace>`, `seldon-secret`, `default-editor`) — подтвердить.
3. **Ресурсы** для CPU-инференса: сейчас requests=limits=2 CPU / 2Gi.
4. Нужен ли `opencv-python` (не headless) — если в среде есть libGL; сейчас headless.
5. Формат запроса к сервису (что присылает вызывающая система):
   `data.ndarray` (пиксели) / base64 (`binData`) / URL картинки? Патч сервера
   поддерживает все три — но полезно знать основной.

## Риски / на что смотреть

- Версия `seldon-core` в образе (1.18.2) должна соответствовать версии оператора
  в кластере (образец прототипа собран под 1.18).
- Предупреждение mlflow про `opencv-python (uninstalled)` безобидно (стоит
  headless-вариант), но при желании можно добавить алиас.
- В S3 `onnx/model.onnx` — external-data (не использовать); pyfunc-модель
  самодостаточна (`artifacts/best.onnx` + `onnx_meta.json`).
- Размер `data.ndarray` с картинкой большой (~6.6 МБ JSON на 640×640) — при
  больших запросах учесть лимиты gRPC/ingress.
