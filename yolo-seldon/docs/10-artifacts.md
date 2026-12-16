# Артефакты (`artifacts/artifacts/`) — что реально лежит в S3-папке

Путь: `/home/palkan/git/dognauts/demo/passport-ANPR/yolo-seldon/artifacts/artifacts/`
(двойная вложенность — как будто скачали корень бакета/префикса `artifacts`).

```
artifacts/artifacts/
├── onnx/
│   ├── MLmodel                 # flavor: onnx  (+ python_function)
│   ├── model.onnx              # 96 962 B  <-- ONNX с EXTERNAL DATA (см. ниже!)
│   ├── b97c00b2-f939-11f1-839b-2676b287ae49   # 12 705 984 B — внешние веса
│   ├── best.onnx               # 12 796 983 B — self-contained ONNX (артефакт рана)
│   ├── conda.yaml
│   ├── requirements.txt
│   └── python_env.yaml
├── pyfunc/
│   ├── MLmodel                 # flavor: python_function (loader=mlflow.pyfunc.model)
│   ├── python_model.pkl        # 5 019 B — сериализованный YOLOOnnxModel
│   ├── conda.yaml
│   ├── requirements.txt
│   ├── python_env.yaml
│   └── artifacts/
│       ├── best.onnx           # 12 796 984 B — рабочая ONNX (self-contained)
│       └── onnx_meta.json      # names/imgsz/conf/iou
├── weights/best.pt             # 6 514 538 B — веса YOLOv8n (PyTorch)
├── train/ ... val/ ... test/   # PNG-метрики + results.csv
```

## onnx/MLmodel (flavor onnx)

```yaml
artifact_path: onnx
flavors:
  onnx:
    data: model.onnx
    onnx_version: 1.17.0
    providers: [CUDAExecutionProvider, CPUExecutionProvider]
  python_function:
    data: model.onnx
    loader_module: mlflow.onnx
    python_version: 3.10.11
    env: {conda: conda.yaml, virtualenv: python_env.yaml}
mlflow_version: 2.21.0
model_size_bytes: 12802946
model_uuid: 1d0affebe3ae461788e0b0a1d706b95a
run_id: <run-id>
utc_time_created: '2026-12-16 10:16:14.555814'
```

`onnx/requirements.txt`:
```
mlflow==2.21.0
numpy==1.24.4
onnx==1.17.0
onnxruntime==1.23.2
```

### ⚠️ Важный нюанс: `onnx/model.onnx` — это external-data ONNX

- Файл `model.onnx` весит **96 КБ**, а `MLmodel` заявляет `model_size_bytes: 12802946`
  (~12.8 МБ) — число совпадает с размером `best.onnx`/внешнего файла.
- Внутри `model.onnx` (проверено через `strings`/поиск по байтам) присутствуют
  строки `location` и имя `b97c00b2-f939-11f1-839b-2676b287ae49` (72 вхождения) —
  это ссылки на **внешние данные весов**.
- Значит `onnx/model.onnx` САМ ПО СЕБЕ не является полноценной моделью:
  требует рядом лежащего файла `b97c00b2-...`. Скорее всего это артефакт
  дедупликации MLflow (файл-веса залогирован отдельно под UUID-именем).
- `onnx/best.onnx` (12.8 МБ) и `pyfunc/artifacts/best.onnx` (12.8 МБ) — **разные**
  по md5 (см. ниже), но оба self-contained.

md5:
```
524e586391def998299e44935a6bde27  onnx/best.onnx
8ca5b6a361261810accc6322e0a97ec7  onnx/b97c00b2-f939-11f1-839b-2676b287ae49
3233b5bc18426587c2faba96419773e8  pyfunc/artifacts/best.onnx
```
Все три файла имеют одинаковый префикс заголовка
`0807 1207 7079 746f 7263 681a 0632 2e31 342e 31` =
ONNX ir_version=7, producer `pytorch 2.14.1`.

> Вывод для деплоя: если в Seldon грузить ONNX, брать **self-contained**
> `pyfunc/artifacts/best.onnx` (или `onnx/best.onnx`), а НЕ `onnx/model.onnx`.

## pyfunc/MLmodel (flavor python_function)

```yaml
artifact_path: pyfunc
flavors:
  python_function:
    artifacts:
      meta:
        path: artifacts/onnx_meta.json
        uri: <workdir>/runs/detect/idd_passport_fields_yolov8n/onnx_meta.json
      onnx:
        path: artifacts/best.onnx
        uri: <workdir>/runs/detect/idd_passport_fields_yolov8n/weights/best.onnx
    cloudpickle_version: 2.2.1
    loader_module: mlflow.pyfunc.model
    python_model: python_model.pkl
    python_version: 3.10.11
mlflow_version: 2.21.0
model_size_bytes: 12802652
run_id: <run-id>
utc_time_created: '2026-12-16 10:16:22.316065'
```

`pyfunc/requirements.txt`:
```
mlflow==2.21.0
cloudpickle==2.2.1
defusedxml==0.7.1
numpy==1.24.4
onnxruntime==1.23.2
opencv-python==4.11.0.86
```

`pyfunc/artifacts/onnx_meta.json`:
```json
{
  "names": {
    "0":"type","1":"code","2":"number","3":"surname","4":"surname_eng",
    "5":"name","6":"name_eng","7":"nationality","8":"nationality-nationality_eng",
    "9":"gender","10":"birth_date","11":"birth_place","12":"birth_place_eng",
    "13":"birth_country","14":"issue_date","15":"expiry_date","16":"authority",
    "17":"authority_eng","18":"authority_line0","19":"authority_line1",
    "20":"height","21":"mrz_line0","22":"mrz_line1","23":"photo","24":"face"
  },
  "imgsz": 640,
  "conf": 0.25,
  "iou": 0.45
}
```
(25 классов, `imgsz=640`, `conf=0.25`, `iou=0.45`.)

`python_model.pkl` — это cpickle `YOLOOnnxModel` (класс определён в ноутбуке,
Cell 24). Логика: letterbox → ONNXRuntime → порог conf → `cv2.dnn.NMSBoxes` →
обратный маппинг в координаты оригинала → список боксов. Полный исходник — в
`30-notebook.md`.

## Итог: что грузить в Seldon (вариант B)

Для кастомного сервера достаточно:
- `best.onnx` (self-contained, напр. `pyfunc/artifacts/best.onnx`);
- `onnx_meta.json` (классы/параметры) — можно вшить в образ либо скачивать рядом.
