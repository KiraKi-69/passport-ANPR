# Чарт `modelm2/` — как сейчас деплоится MLflow-модель в Seldon Core v1

Это шаблон, по которому «обычно» деплоят в `modelmv2`. Ниже — дословно, с
разбором. Чарт целиком основан на `machinelearning.seldon.io/v1alpha2` (Seldon
Core **v1**).

## Chart.yaml

```yaml
apiVersion: v2
name: modelm2
version: 0.1.0
description: modelm2
type: application
app.dognauts:
  subjectArea: online-services
  sourceMetafileRepo: https://<git-host>/<org>/metamart.git
  sourceMetafileBranch: main
  sourceMetafileName: online_model_inference/meta-online-inference-seldon-v1.yaml
annotations:
  app.dognauts/platform-generated: true
  app.dognauts/subjectArea: online-services
```

## values.yaml (общая часть)

```yaml
subjectArea: online-services
apiVersion: machinelearning.seldon.io/v1alpha2
protocol: seldon          # seldon (v1), REST
transport: rest
specAnnotations:
  "proxy.istio.io/config": |
    proxyMetadata:
      ISTIO_META_DNS_CAPTURE: "false"
  "traffic.sidecar.istio.io/excludeOutboundPorts": "9000"
metadata:
  labels:
    components: seldon-core
    entity: online-model
predictors:
  modelm2:
    name: modelm2
    componentSpec:
      terminationGracePeriodSeconds: 0
      containers:
        model:
          name: model
          image: registry.example.com/test-images/mlflowserver:test09   # <-- КАСТОМНЫЙ образ
          env:
            - {name: GUNICORN_WORKERS, value: "2"}
            - {name: GUNICORN_THREADS, value: "2"}
          liveness:
            httpGet: {path: /health/ping, port: http, scheme: HTTP}
            initialDelaySeconds: 80
            periodSeconds: 5
            successThreshold: 1
            failureThreshold: 25
    graph:
      name: model
      type: MODEL
      implementation: MLFLOW_SERVER
      endpoint: {type: rest}
      children: []
```

## values-dev.yaml (dev-оверрайд)

```yaml
namespace: <namespace>
predictors:
  modelm2:
    name: modelm2
    replicas: 1
    componentSpec:
      serviceAccountName: default-editor
      containers:
        model:
          name: model
          resources:
            requests: {cpu: "2", memory: "2Gi"}
            limits:   {cpu: "2", memory: "2Gi"}
    graph:
      name: model
      modelUri: s3://<bucket>/mlflow/1/<run-id>/artifacts/model
      envSecretRefName: seldon-secret
      children: []
```

## Шаблоны

- `templates/seldon-deployment.yaml` (615 строк) — рендерит объект `SeldonDeployment`.
  Полностью пробрасывает все поля из values: `predictors[].graph{name,type,implementation,
  modelUri,envSecretRefName,endpoint,parameters,methods,children,...}`,
  `componentSpecs[].spec.{containers,initContainers,volumes,serviceAccountName,securityContext}`,
  `hpaSpec`, `kedaSpec`, `pdbSpec`, `explainer`, `svcOrchSpec` и т.д.
  - `metadata.name: {{ .Release.Name }}-inference`, `namespace: {{ .Values.namespace }}`.
  - В контейнеры жёстко добавляется `securityContext` (runAsUser/Group 1000,
    drop ALL).
- `templates/_helpers.tpl` (594 строки) — определяет:
  - `seldon.graph.node` — рекурсивный рендер узла графа (`children` вложенно);
  - `seldon.container` / `seldon.container-s` — рендер контейнера (image, args, env,
    envFrom, volumeMounts, resources, probes, lifecycle). Есть спец-обработка env
    `MODEL_METADATA` (YAML из values).
  - `common.helm-labels` — базовые метки (`app.kubernetes.io/managed-by/instance/revision`,
    `app.dognauts/subjectArea`).

## Что это значит для YOLO

Ключевые поля чарта, которые будем менять:

| Поле | Сейчас | Для YOLO (вариант B) |
|---|---|---|
| `graph.implementation` | `MLFLOW_SERVER` | оставляем `MLFLOW_SERVER` |
| `graph.modelUri` | `s3://.../artifacts/model` | `s3://<bucket>/mlflow/7/<run-id>/artifacts/pyfunc` |
| `componentSpec.containers.model.image` | `.../mlflowserver:test09` | наш образ `.../mlflowserver-yolov8n:test03` (с `onnxruntime`+`opencv`+патч сервера) |

| `graph.name` | `model` | `model` |
| `graph.endpoint.type` | `rest` | `rest` |


> Важно (проверено по оператору Seldon, см. `50-seldon-v1-contract.md`):
> для контейнера, описанного **вручную** в `componentSpec` и НЕ имеющего
> `implementation`, оператор:
>  - НЕ добавляет `MODEL_NAME`, но прокидывает `PREDICTIVE_UNIT_ID` = имя узла графа;
>  - при заданном `graph.modelUri` добавляет rclone init-контейнер, качающий
>    данные в `/mnt/models`, и НЕ добавляет `PREDICTIVE_UNIT_PARAMETERS` с `model_uri`
>    автоматически (это делается только для prepack-серверов);
>  - добавляет порты/probes, определяет `ENDPOINT_TYPE`/порты;
>  - `MODEL_NAME` нужно задать в образе/Dockerfile вручную (env `MODEL_NAME`).
