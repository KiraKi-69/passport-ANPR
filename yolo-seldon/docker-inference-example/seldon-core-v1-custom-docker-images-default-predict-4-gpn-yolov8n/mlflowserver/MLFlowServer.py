"""MLflow server для Seldon Core v1 с нормализацией изображений.

Основан на seldon-core `servers/mlflowserver/mlflowserver/MLFlowServer.py`
(v1.18.x), но перед вызовом pyfunc-модели приводит любой вход Seldon к
BGR-uint8 изображению (H, W, 3). Это необходимо, т.к.:

  * `data.ndarray` из JSON приходит как int/float массив (не uint8), и
    pyfunc-обёртка YOLOv8 (`YOLOOnnxModel`) падает в `cv2.cvtColor`;
  * `binData` / `strData` приходят строкой/байтами, а обёртка умеет их
    декодировать только из пути к файлу или PIL.Image.

Сервер специализирован под image-модели (YOLO); для табличных моделей
используйте штатный образ `seldonio/mlflowserver`.
"""
import base64
import logging
import os

import cv2
import numpy as np
import pandas as pd
import yaml

from mlflow import pyfunc
from seldon_core import Storage
from seldon_core.user_model import SeldonComponent, SeldonNotImplementedError
from typing import Dict, List, Union

logger = logging.getLogger()

MLFLOW_SERVER = "model"


def _decode_image(data) -> np.ndarray:
    """Приводит произвольный вход к BGR uint8 изображению (H, W, 3)."""
    # bytes -> закодированный файл изображения
    if isinstance(data, (bytes, bytearray)):
        arr = np.frombuffer(bytes(data), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("cannot decode image from bytes")
        return img

    # str -> base64 либо путь к файлу
    if isinstance(data, str):
        try:
            raw = base64.b64decode(data, validate=True)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                return img
        except Exception:  # noqa: BLE001 - не base64, пробуем как путь
            pass
        img = cv2.imread(data)
        if img is None:
            raise ValueError("cannot read image from path/base64: %s" % data)
        return img

    # PIL.Image -> RGB, конвертируем в BGR
    try:
        from PIL import Image

        if isinstance(data, Image.Image):
            return cv2.cvtColor(np.array(data), cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001 - PIL может быть не нужен
        pass

    # ndarray / вложенный список
    arr = np.asarray(data)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _normalize_input(X):
    """Преобразует X в список BGR-uint8 изображений для pyfunc-модели."""
    if isinstance(X, (list, tuple)) and len(X) > 0:
        # Батч. Отличаем "список изображений" от "одного изображения-списка":
        # у изображения после np.asarray будет ndim == 3.
        items = []
        for item in X:
            arr = np.asarray(item)
            if arr.ndim >= 3:
                items.append(item)
            else:
                # строка/байты/base64 внутри списка
                items.append(_decode_image(item))
        if items and all(np.asarray(i).ndim >= 3 for i in items):
            return [_decode_image(i) for i in items]
    return [_decode_image(X)]


class MLFlowServer(SeldonComponent):
    def __init__(self, model_uri: str, xtype: str = "ndarray"):
        super().__init__()
        logger.info("Creating MLFlow server with URI %s", model_uri)
        logger.info("xtype: %s", xtype)
        self.model_uri = model_uri
        self.xtype = xtype
        self.ready = False
        self.column_names = None

    def load(self):
        logger.info("Downloading model from %s", self.model_uri)
        model_folder = Storage.download(self.model_uri)
        self._model = pyfunc.load_model(model_folder)
        self.ready = True

    def predict(
        self, X, feature_names: List[str] = [], meta: Dict = None
    ) -> Union[np.ndarray, List, Dict, str, bytes]:
        import requests

        if not self.ready:
            raise requests.HTTPError("Model not loaded yet")

        images = _normalize_input(X)
        logger.debug("Predicting on %d image(s)", len(images))
        result = self._model.predict(images)

        if isinstance(result, pd.DataFrame):
            if self.column_names is None:
                self.column_names = result.columns.to_list()
            result = result.to_numpy()

        return result

    def init_metadata(self):
        file_path = os.path.join(self.model_uri, "metadata.yaml")
        try:
            with open(file_path, "r") as f:
                return yaml.safe_load(f.read())
        except FileNotFoundError:
            logger.debug("metadata file %s does not exist", file_path)
            return {}
        except yaml.YAMLError:
            logger.error(
                "metadata file %s present but does not contain valid yaml", file_path
            )
            return {}

    def class_names(self):
        if self.column_names is not None:
            return self.column_names

        raise SeldonNotImplementedError("prediction result is not a dataframe")
