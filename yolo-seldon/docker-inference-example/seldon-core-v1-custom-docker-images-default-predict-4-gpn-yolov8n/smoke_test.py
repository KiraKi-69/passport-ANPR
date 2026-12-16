"""Smoke-тест образа: загрузка MLflow pyfunc-модели YOLOv8n и инференс.

Запускается ВНУТРИ контейнера mlflowserver-yolov8n, окружение conda `mlflow`.
Ожидает:
  - модель в /mnt/models (смонтирована папка artifacts/artifacts/pyfunc);
  - тестовое изображение в /mnt/test.jpg.
"""
import os
import time

import cv2
import numpy as np

from MLFlowServer import MLFlowServer

MODEL_URI = os.environ.get("MODEL_URI_TEST", "/mnt/models")
IMG_PATH = os.environ.get("IMG_PATH_TEST", "/mnt/test.jpg")

t0 = time.time()
server = MLFlowServer(model_uri=MODEL_URI)
server.load()
print("LOAD OK in %.1fs (ready=%s)" % (time.time() - t0, server.ready))

image = cv2.imread(IMG_PATH)
if image is None:
    raise SystemExit("cannot read image: %s" % IMG_PATH)
print("image shape:", image.shape)

t1 = time.time()
boxes = server.predict(image, [])
print("PREDICT OK in %.1fs" % (time.time() - t1))
print("type:", type(boxes).__name__, "count:", len(boxes))

# boxes — список списков (батч из одного изображения): [[{...}, ...]]
first = boxes[0] if boxes and isinstance(boxes[0], list) else boxes
for b in (first or [])[:5]:
    print("  ", b)
print("total boxes:", len(first or []))
