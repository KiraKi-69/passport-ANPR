# Источники и методы проверки

Всё, что касается Seldon Core v1 и MLflow, проверено по публичным исходникам
(ветка `master` на GitHub). Локально в `/tmp` (за пределами рабочей папки, только
для чтения исходников) скачаны:

- `operator/controllers/seldondeployment_controller.go`
- `operator/controllers/seldondeployment_prepackaged_servers.go`
- `operator/controllers/model_initializer_injector.go`
- `operator/apis/machinelearning.seldon.io/v1/seldondeployment_types.go`
- `python/seldon_core/microservice.py`
- `python/seldon_core/wrapper.py`
- `python/seldon_core/seldon_methods.py`
- `python/seldon_core/user_model.py`
- `python/seldon_core/utils.py`
- `python/seldon_core/env_utils.py`
- `python/seldon_core/flask_utils.py`
- `servers/mlflowserver/mlflowserver/MLFlowServer.py`
- доки: `doc/source/servers/{overview,mlflow,custom}.md`, `doc/source/python/python_wrapping_docker.md`

Базовый URL: `https://raw.githubusercontent.com/SeldonIO/seldon-core/master/...`
(`docs.seldon.io` из окружения не отдавался — ошибка соединения; использовался
GitHub raw).

## Ключевые выдержки

### MLFlowServer (`servers/mlflowserver/.../MLFlowServer.py`)
```python
class MLFlowServer(SeldonComponent):
    def __init__(self, model_uri: str, xtype: str = "ndarray"):
        ...
    def load(self):
        model_folder = Storage.download(self.model_uri)
        self._model = pyfunc.load_model(model_folder)
    def predict(self, X, feature_names=[], meta=None):
        if self.xtype == "ndarray":
            result = self._model.predict(X)      # X = numpy массив
        else:
            result = self._model.predict(pd.DataFrame(...))
```
=> `MLFLOW_SERVER` кормит pyfunc **ndarray/DataFrame**, а не путь к файлу.

### Оператор: `addModelDefaultServers`
```go
uriParam := machinelearningv1.Parameter{Name: "model_uri", Type: "STRING",
                                        Value: DefaultModelLocalMountPath}  // /mnt/models
...
mi.InjectModelInitializer(deploy, c.Name, pu.ModelURI, pu.ServiceAccountName,
                          envSecretRefName, pu.StorageInitializerImage)
```
### Оператор: ветка для кастомного контейнера
```go
} else if pu.ModelURI != "" { // add model uri initializer for non server components
    ...
    mi.InjectModelInitializer(deploy, c.Name, pu.ModelURI, ...)
}
```
### Оператор: env кастомному контейнеру (createContainerService)
```go
con.Env = append(con.Env, []corev1.EnvVar{
    {Name: machinelearningv1.ENV_PREDICTIVE_UNIT_ID, Value: con.Name},
    {Name: machinelearningv1.ENV_PREDICTIVE_UNIT_IMAGE, Value: con.Image},
    {Name: machinelearningv1.ENV_PREDICTOR_ID, Value: p.Name},
    {Name: machinelearningv1.ENV_PREDICTOR_LABELS, Value: string(labels)},
    {Name: machinelearningv1.ENV_SELDON_DEPLOYMENT_ID, Value: mlDep.ObjectMeta.Name},
    ...
})
addPortEnvs(pu, con)   // *_HTTP_SERVICE_PORT / *_GRPC_SERVICE_PORT
addModelEnvs(pu, con)  // PREDICTIVE_UNIT_PARAMETERS (только если pu.Parameters != [])
```
`MODEL_NAME` здесь **не** выставляется.

### `construct_response_json` (формат ответа)
```python
if isinstance(client_raw_response, dict):
    response["jsonData"] = client_raw_response
elif isinstance(client_raw_response, (bytes, bytearray)):
    response["binData"] = base64.b64encode(client_raw_response).decode("utf-8")
elif isinstance(client_raw_response, str):
    response["strData"] = client_raw_response
else:  # ndarray / list
    response["data"][...] = ...
```
