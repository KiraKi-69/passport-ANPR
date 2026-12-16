# Ноутбук `train_yolov8_v2.ipynb` — обучение, экспорт, регистрация, инференс

Титул: «YOLOv8: распознавание документов (IDD)». Python **3.10.11**, kernel
`Python 3 (ipykernel)`. Ноутбук большой (12.2 МБ) из-за сохранённых выводов
(картинки метрик); здесь — только суть.

## Что делает по шагам

1. Проверяет наличие датасета `datasets/idd_passport/data.yaml`, читает классы (`NAMES`).
2. Считает распределение классов и рисует ground truth.
3. Инициализирует MLflow (эксперимент `OCR`), логирует параметры/теги.
4. Обучает **YOLOv8n** (`model.train(...)`), экспортирует в **ONNX**, валидирует (`val`), тестирует (`test`).
5. Логирует метрики (по эпохам и val/test), картинки, веса `best.pt`.
6. Регистрирует в MLflow Registry две модели: **onnx** и **pyfunc**.
7. Проверяет загрузку pyfunc и делает тестовый инференс.

### Ключевые параметры (Cell 1)

```python
TRAIN_PRESET = "passport_fields"
MODEL_NAME = "yolov8n.pt"
EPOCHS = 10
IMGSZ = 640
BATCH = 16 (или 8 на WSL)
SEED = 42
RUN_NAME = f"idd_{TRAIN_PRESET}_yolov8n"      # idd_passport_fields_yolov8n
RUN_DIR  = PROJECT / RUN_NAME
BEST_WEIGHTS = RUN_DIR / "weights" / "best.pt"
```

### MLflow (Cell 10)

```python
os.environ["MLFLOW_TRACKING_TOKEN"] = open("<TOKEN_FILE>").read().strip()
experiment_name = "OCR"                        # эксперимент
mlflow.set_experiment(experiment_id=experiment_id)
mlflow.log_params({... "num_classes": len(NAMES) ...})
mlflow.set_tags({"framework": "ultralytics", "task": "detect"})
```

Tracking URI (из окружения/вывода):
`https://<platform-host>/project-api/<PROJECT>/mlflow/`.

### Обучение (Cell 11)

```python
model = YOLO(MODEL_NAME)
train_results = model.train(
    data=str(DATA_YAML), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH,
    device=DEVICE, workers=WORKERS, project=str(PROJECT), name=RUN_NAME,
    exist_ok=True, seed=SEED, patience=20, plots=True, val=True, verbose=True,
)
# метрики по эпохам из results.csv -> mlflow.log_metrics(step=epoch)
# артефакты: results.png/csv, confusion_matrix*, labels.jpg -> artifact "train"
# best.pt -> artifact "weights"
```

### Экспорт ONNX + регистрация (Cell 24)

```python
onnx_path = Path(best.export(format="onnx", imgsz=IMGSZ, opset=12, device=DEVICE, nms=False))
# в логе: "ONNX: starting export with onnx 1.17.0 opset 12", "(12.2 MB)"
#         "output shape(s) (1, 29, 8400)"

INFER_CONF = 0.25
INFER_IOU  = 0.45
ONNX_META = RUN_DIR / "onnx_meta.json"
ONNX_META.write_text(json.dumps({"names": {...}, "imgsz": IMGSZ,
                                 "conf": INFER_CONF, "iou": INFER_IOU}))

ONNX_REGISTERED_NAME   = "idd_passport_fields_yolov8n_onnx"
PYFUNC_REGISTERED_NAME = "idd_passport_fields_yolov8n_pyfunc"

onnx_info = mlflow.onnx.log_model(onnx_model=onnx_model,
                                  registered_model_name=ONNX_REGISTERED_NAME,
                                  artifact_path="onnx")
pyfunc_info = mlflow.pyfunc.log_model(python_model=YOLOOnnxModel(),
                                      artifacts={"onnx": str(onnx_path), "meta": str(ONNX_META)},
                                      registered_model_name=PYFUNC_REGISTERED_NAME,
                                      artifact_path="pyfunc")
```

Выводы: `ONNX залогирован: runs:/<run-id>/onnx` (v1),
`PyFunc залогирован: runs:/<run-id>/pyfunc` (v1).
## Полный исходник обёртки `YOLOOnnxModel` (Cell 24)

```python
import inspect, json
import mlflow.onnx, mlflow.pyfunc, onnx

class YOLOOnnxModel(mlflow.pyfunc.PythonModel):
    """PyFunc-обёртка YOLOv8: letterbox -> ONNXRuntime -> NMS."""

    def load_context(self, context):
        import onnxruntime as ort
        meta = json.loads(Path(context.artifacts["meta"]).read_text(encoding="utf-8"))
        self.names = {int(k): v for k, v in meta["names"].items()}
        self.imgsz = int(meta["imgsz"])
        self.conf = float(meta["conf"])
        self.iou = float(meta["iou"])
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.session = ort.InferenceSession(context.artifacts["onnx"], providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def _letterbox(image, new_shape, color=(114, 114, 114)):
        h, w = image.shape[:2]
        r = min(new_shape / h, new_shape / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (new_shape - nw) / 2, (new_shape - nh) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                    cv2.BORDER_CONSTANT, value=color)
        return padded, r, left, top

    def _predict_one(self, image):
        orig_h, orig_w = image.shape[:2]
        padded, r, pad_x, pad_y = self._letterbox(image, self.imgsz)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(np.transpose(blob, (2, 0, 1))[None])
        output = self.session.run(None, {self.input_name: blob})[0]
        pred = np.squeeze(output, axis=0)
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        class_scores = pred[:, 4:]
        cls_ids = class_scores.argmax(axis=1)
        scores = class_scores[np.arange(len(cls_ids)), cls_ids]
        keep = scores >= self.conf
        if not np.any(keep):
            return []
        cx, cy, bw, bh = cx[keep], cy[keep], bw[keep], bh[keep]
        cls_ids, scores = cls_ids[keep], scores[keep]
        x1, y1 = cx - bw / 2, cy - bh / 2
        xywh = np.stack([x1, y1, bw, bh], axis=1)
        indices = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.iou)
        indices = np.asarray(indices).reshape(-1)
        boxes = []
        for idx in indices:
            bx1 = (x1[idx] - pad_x) / r
            by1 = (y1[idx] - pad_y) / r
            bx2 = (x1[idx] + bw[idx] - pad_x) / r
            by2 = (y1[idx] + bh[idx] - pad_y) / r
            boxes.append({
                "class": self.names[int(cls_ids[idx])],
                "confidence": round(float(scores[idx]), 4),
                "x1": round(float(np.clip(bx1, 0, orig_w)), 1),
                "y1": round(float(np.clip(by1, 0, orig_h)), 1),
                "x2": round(float(np.clip(bx2, 0, orig_w)), 1),
                "y2": round(float(np.clip(by2, 0, orig_h)), 1),
            })
        boxes.sort(key=lambda item: item["confidence"], reverse=True)
        return boxes

    def predict(self, context, model_input):
        if isinstance(model_input, (str, Path, np.ndarray, Image.Image)):
            model_input = [model_input]
        results = []
        for item in model_input:
            if isinstance(item, (str, Path)):
                image = cv2.imread(str(item))
                if image is None:
                    raise FileNotFoundError(f"Не удалось прочитать изображение: {item}")
            elif isinstance(item, Image.Image):
                image = cv2.cvtColor(np.array(item), cv2.COLOR_RGB2BGR)
            else:
                image = np.asarray(item)
            results.append(self._predict_one(image))
        return results
```

> Ключевой факт: `predict()` принимает **путь к файлу (str/Path)**, PIL Image или
> ndarray, а не пиксели Seldon-протокола. В ноутбуке его вызывали как
> `loaded_pyfunc.predict([str(sample)])`.


## Тестовый инференс, который реально выполнялся (сохранённые выводы)

### Cell 19 — ultralytics `predict` по `best.pt` на 6 картинках test
```
Results saved to .../idd_passport_fields_yolov8n_predict
Сохранено: .../idd_passport_fields_yolov8n_predictions_grid.png
```

### Cell 21 — один снимок (`best.pt`, `result.plot()`)
Результат (обрезано):
```
class                        confidence   x1     y1     x2     y2
number                         0.979619  412.0  79.8  485.3   95.9
authority                      0.965563  193.2  427.5 355.4  443.1
gender                         0.959814  456.5  301.8 480.5  316.9
nationality-nationality_eng    0.959223  193.0  259.9 389.6  275.3
surname                        0.953293  192.5  121.8 254.6  137.3
photo                          0.949330   38.4  131.1 163.3  369.7
...
```

### Cell 24 — проверка загрузки PyFunc-модели (ГЛАВНОЕ)
```
PyFunc-инференс: 62_jpg.rf.ba38d3f64892bc97a499efdfaaad7c6b.jpg, найдено: 18
   class                        confidence     x1     y1     x2     y2
0  number                         0.9796  412.0   79.8  485.3   95.9
1  authority                      0.9656  193.2  427.5  355.4  443.1
...
```
Т.е. pyfunc-обёртка была реально загружена и вызвана на строке-пути, вернула
18 боксов — совпадает с `best.pt`.

### Как грузить и сервить (из вывода ноутбука)
```
mlflow.pyfunc.load_model('models:/idd_passport_fields_yolov8n_pyfunc@champion')
mlflow.onnx.load_model('models:/idd_passport_fields_yolov8n_onnx@champion')
mlflow models serve -m models:/idd_passport_fields_yolov8n_pyfunc@champion
```

## Окружение / офлайн-зеркала

- В выводах встречается pip-зеркало `https://pypi-mirror.gitverse.ru/simple/` и
  прямые ссылки, например:
  - `onnxruntime-1.23.2-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`
  - `onnxslim-0.1.99-py3-none-any.whl`
  - `coloredlogs-15.0.1-...whl`, `humanfriendly-10.1-...whl`
- Версии: ultralytics 8.4.200, torch 2.14.1+cpu, mlflow 2.21.0, onnx 1.17.0.
- Значит в целевом окружении разумно ставить зависимости через это зеркало
  (учитывать в Dockerfile/requirements).

