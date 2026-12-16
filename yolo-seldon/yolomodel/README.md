# yolomodel — Helm-чарт YOLOv8n для Seldon Core v1

Деплой MLflow **pyfunc**-модели YOLOv8n (детекция 25 полей паспорта) через
prepackaged-сервер `MLFLOW_SERVER`. Структура чарта повторяет `modelm2`.

## Состав

| Файл | Назначение |
|---|---|
| `Chart.yaml` | метаданные чарта |
| `values.yaml` | общие значения (образ, graph `MLFLOW_SERVER`, probes) |
| `values-dev.yaml` | dev-оверрайд (namespace, `modelUri` в S3, ресурсы, secret) |
| `templates/seldon-deployment.yaml` | рендер объекта `SeldonDeployment` |
| `templates/_helpers.tpl` | хелперы (`seldon.graph.node`, `seldon.container`, метки) |

## Установка

```console
helm upgrade --install yolo ./yolomodel \
  -f yolomodel/values.yaml \
  -f yolomodel/values-dev.yaml \
  --namespace <namespace>
```

Проверка рендера без установки:

```console
helm template yolo yolomodel -f yolomodel/values.yaml -f yolomodel/values-dev.yaml \
  --namespace <namespace>
```

## Ключевые поля

- `graph.implementation: MLFLOW_SERVER`, `graph.endpoint.type: rest`;
- `graph.modelUri`: путь к pyfunc-модели в S3
  (`s3://<bucket>/mlflow/7/<run-id>/artifacts/pyfunc`);
- `graph.envSecretRefName: seldon-secret` — креды для rclone (S3);
- `componentSpec.containers.model.image` — кастомный образ
  `mlflowserver-yolov8n` (с `onnxruntime` + `opencv` + патченным сервером).

## Запрос к сервису

```console
curl -X POST http://<svc>/seldon/<namespace>/yolo-inference/api/v1.0/predictions \
  -H 'Content-Type: application/json' \
  --data '{"data": {"ndarray": <изображение HWC .tolist()>}}'
# либо {"binData": "<base64 изображения>"}
```

Ответ: `{"data": {"ndarray": [[ {class, confidence, x1, y1, x2, y2}, ... ]]}}`.
