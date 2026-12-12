"""Label Studio ML backend for the passport-field YOLOv8 model.

The backend receives tasks from Label Studio, runs Ultralytics YOLO inference and
returns regions in Label Studio's ``rectanglelabels`` format.

Environment variables
---------------------
YOLO_MODEL_PATH   Path to .pt weights. If empty, the backend looks for
                  ``labelstudio_backend/models/best.pt`` and then for the newest
                  ``runs/detect/*/weights/best.pt``.
YOLO_DEVICE       ``0`` for CUDA, ``cpu`` for CPU (default: auto).
YOLO_CONF         Default confidence threshold (default: 0.25).
YOLO_IOU          NMS IoU threshold (default: 0.45).
YOLO_IMGSZ        Inference image size (default: 640).
S3_ENDPOINT_URL   S3/MinIO endpoint for ``s3://`` URIs (default: AWS endpoint).
S3_REGION         S3 region (optional).
S3_CACHE_DIR      Directory where downloaded ``s3://`` objects are cached
                  (default: /tmp/s3-cache).
S3_CACHE_MAX_MB   Max size of the S3 cache in megabytes; the oldest, least
                  recently used objects are evicted beyond it (default: 2048).
S3_CACHE_TTL      Optional max age of a cached object in seconds; 0 disables
                  age-based eviction (default: 0).
S3_VERIFY         Verify TLS certificate for S3 (default: true; set false for
                  self-signed MinIO).
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests
import torch
from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse
from ultralytics import YOLO
import urllib.parse

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Label Studio creates a new model instance per request, so weights must be cached
# at module level. Key: resolved weight path; value: (mtime, model).
_MODEL_CACHE: Dict[str, tuple[int, YOLO]] = {}
_MODEL_CACHE_LOCK = threading.Lock()
# Ultralytics keeps a predictor on the model instance, so serialize concurrent calls.
_INFERENCE_LOCK = threading.Lock()
# S3 cache eviction must not race with concurrent downloads.
_S3_CACHE_LOCK = threading.Lock()


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


class YOLOBackend(LabelStudioMLBase):
    """Ultralytics YOLOv8 object detection backend for Label Studio."""

    def setup(self) -> None:
        self._model: Optional[YOLO] = None
        self._model_path: Optional[Path] = None
        self._names: Dict[int, str] = {}
        self._conf = _env_float("YOLO_CONF", 0.25)
        self._iou = _env_float("YOLO_IOU", 0.45)
        self._imgsz = _env_int("YOLO_IMGSZ", 640)
        env_device = os.getenv("YOLO_DEVICE", "").strip()
        self._device = env_device or ("0" if torch.cuda.is_available() else "cpu")
        self.set("model_version", "not-loaded")

    def _resolve_model_path(self) -> Path:
        env_path = os.getenv("YOLO_MODEL_PATH", "").strip()
        candidates: list[Path] = []
        if env_path:
            candidates.append(Path(env_path).expanduser())

        candidates.append(BACKEND_DIR / "models" / "best.pt")

        # Local layout: <project>/runs next to <project>/labelstudio_backend.
        # Docker layout: the backend is copied to /app, so runs is mounted at
        # /app/runs (BACKEND_DIR), not at PROJECT_ROOT/runs.
        seen: set[Path] = set()
        for runs_dir in (PROJECT_ROOT / "runs" / "detect", BACKEND_DIR / "runs" / "detect"):
            if not runs_dir.is_dir():
                continue
            for path in sorted(
                runs_dir.glob("*/weights/best.pt"),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            ):
                if path not in seen:
                    seen.add(path)
                    candidates.append(path)

        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()

        checked = "\n".join(f"  - {path}" for path in candidates)
        raise FileNotFoundError(
            "YOLO weights were not found. Set YOLO_MODEL_PATH or put best.pt into "
            f"labelstudio_backend/models/. Checked:\n{checked}"
        )

    def _get_model(self) -> YOLO:
        if self._model is not None:
            return self._model

        path = self._resolve_model_path()
        cache_key = str(path)
        mtime = int(path.stat().st_mtime)

        with _MODEL_CACHE_LOCK:
            cached = _MODEL_CACHE.get(cache_key)
            if cached is not None and cached[0] == mtime:
                logger.debug("Reusing cached YOLO model: %s", path)
                self._model = cached[1]
            else:
                logger.info("Loading YOLO model: %s (device=%s)", path, self._device)
                model = YOLO(str(path))
                _MODEL_CACHE[cache_key] = (mtime, model)
                self._model = model
                logger.info(
                    "Model labels: %s",
                    [str(value) for value in model.names.values()],
                )

        self._names = {int(key): str(value) for key, value in self._model.names.items()}
        self._model_path = path
        self.set("model_version", f"{path.name}:{mtime}")
        return self._model

    def _detect_controls(self) -> list:
        controls = [
            control
            for control in self.label_interface.controls
            if control.tag == "RectangleLabels" and control.to_name
        ]
        if not controls:
            raise ValueError(
                "No <RectangleLabels> control connected to an <Image> was found in "
                "the Label Studio labeling config."
            )
        return controls

    def predict(
        self,
        tasks: List[Dict],
        context: Optional[Dict] = None,
        **kwargs,
    ) -> ModelResponse:
        model = self._get_model()
        controls = self._detect_controls()
        model_version = self.get("model_version") or "unknown"
        predictions = []

        logger.info(
            "Predict: %d task(s) on %s (device=%s, conf=%.2f)",
            len(tasks), model_version, self._device, self._conf,
        )

        for task in tasks:
            started = time.perf_counter()
            regions = []
            for control in controls:
                from_name = control.name
                to_name = control.to_name[0]
                image_key = control.objects[0].value_name
                image_ref = task.get("data", {}).get(image_key)
                if not image_ref:
                    logger.warning("Task %s has no image in '%s'", task.get("id"), image_key)
                    continue

                path = (
                    image_ref
                    if os.path.exists(image_ref)
                    else self.get_local_path(image_ref, task_id=task.get("id"))
                )

                conf = float(
                    control.attr.get("model_score_threshold")
                    or control.attr.get("score_threshold")
                    or self._conf
                )
                label_map = self.build_label_map(from_name, list(self._names.values()))

                with _INFERENCE_LOCK:
                    results = model.predict(
                        source=path,
                        conf=conf,
                        iou=self._iou,
                        imgsz=self._imgsz,
                        device=self._device,
                        verbose=False,
                    )
                boxes = results[0].boxes
                if boxes is None or len(boxes) == 0:
                    logger.debug("Task %s: '%s' has no detections", task.get("id"), image_key)
                    continue

                xywhn = boxes.xywhn.cpu().tolist()
                scores = boxes.conf.cpu().tolist()
                classes = boxes.cls.cpu().tolist()

                for (x, y, w, h), score, cls in zip(xywhn, scores, classes):
                    model_label = self._names.get(int(cls))
                    if model_label not in label_map:
                        continue
                    regions.append(
                        {
                            "from_name": from_name,
                            "to_name": to_name,
                            "type": "rectanglelabels",
                            "value": {
                                "rectanglelabels": [label_map[model_label]],
                                "x": (x - w / 2) * 100,
                                "y": (y - h / 2) * 100,
                                "width": w * 100,
                                "height": h * 100,
                                "rotation": 0,
                            },
                            "score": float(score),
                        }
                    )

            all_scores = [region["score"] for region in regions if "score" in region]
            avg_score = sum(all_scores) / max(len(all_scores), 1)
            predictions.append(
                {
                    "result": regions,
                    "score": avg_score,
                    "model_version": model_version,
                }
            )
            # Одна короткая строка на задачу: что примерно получили/отдали.
            labels = sorted({r["value"]["rectanglelabels"][0] for r in regions})
            logger.info(
                "Task %s: %d region(s) %s avg=%.2f in %.0f ms",
                task.get("id"), len(regions), labels, avg_score,
                (time.perf_counter() - started) * 1000,
            )

        total_regions = sum(len(p["result"]) for p in predictions)
        logger.info(
            "Predict done: %d task(s), %d region(s) total",
            len(predictions), total_regions,
        )
        return ModelResponse(predictions=predictions)

    def fit(self, event, data, **kwargs):
        """Retraining is done outside Label Studio (see notebooks/train_yolov8.ipynb)."""
        logger.warning(
            "fit() is not implemented: retrain YOLO manually and restart the backend "
            "to load the new best.pt"
        )
        return False
    
    def _ls_get(self, full_url: str):
        """GET с автоподбором схемы авторизации (Bearer → Token)."""
        # 1) сначала Bearer (PAT/access)
        access = None
        try:
            access = self._ls_access_token()
        except Exception as exc:
            logger.warning("refresh failed: %s", exc)

        if access:
            r = requests.get(
                full_url,
                headers={"Authorization": f"Bearer {access}"},
                timeout=60,
                stream=True,
            )
            if r.status_code != 401:
                return r
            logger.info("Bearer → 401, retrying with Token")

        # 2) fallback — legacy token (тот же PAT, но схема Token)
        pat = os.getenv("LABEL_STUDIO_API_KEY") or ""
        r = requests.get(
            full_url,
            headers={"Authorization": f"Token {pat}"},
            timeout=60,
            stream=True,
        )
        return r
    def _ls_base_url(self) -> str:
        """Возвращает LABEL_STUDIO_URL с префиксом, без хвостового слэша."""
        return (os.getenv("LABEL_STUDIO_URL") or "").rstrip("/")

    def _ls_access_token(self) -> str:
        """Получить access из PAT через refresh."""
        r = requests.post(
            f"{self._ls_base_url()}/api/token/refresh/",
            json={"refresh": os.getenv("LABEL_STUDIO_API_KEY") or ""},
            timeout=10,
        )
        r.raise_for_status()
        return r.json()["access"]

    def _s3_prune_cache(self, cache_dir: Path) -> None:
        """Удаляет старые объекты из S3-кэша, чтобы он не рос бесконечно.

        Срабатывает по двум правилам (оба опциональны):
        * ``S3_CACHE_TTL``   — объекты старше N секунд удаляются (0 = выкл);
        * ``S3_CACHE_MAX_MB`` — если суммарный размер больше лимита, удаляются
          самые давно использованные файлы (LRU по mtime), пока не влезем.
        """
        max_mb = _env_float("S3_CACHE_MAX_MB", 2048)
        ttl = _env_float("S3_CACHE_TTL", 0)
        if max_mb <= 0 and ttl <= 0:
            return

        with _S3_CACHE_LOCK:
            now = time.time()
            entries = []  # (mtime, size, path)
            total = 0
            for path in cache_dir.rglob("*"):
                if not path.is_file() or path.name.endswith(".part"):
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                entries.append((stat.st_mtime, stat.st_size, path))
                total += stat.st_size

            # 1. По возрасту.
            if ttl > 0:
                for mtime, size, path in entries:
                    if now - mtime > ttl:
                        self._s3_unlink(path)
                        total -= size
                entries = [e for e in entries if e[2].exists()]

            # 2. По размеру — выкидываем самые старые (LRU), пока не влезем.
            limit = max_mb * 1024 * 1024
            if limit > 0 and total > limit:
                for mtime, size, path in sorted(entries):
                    if total <= limit:
                        break
                    self._s3_unlink(path)
                    total -= size
                logger.info("S3 cache pruned to %.1f MiB (limit %.0f MiB)", total / 1048576, max_mb)

    @staticmethod
    def _s3_unlink(path: Path) -> None:
        try:
            path.unlink()
            logger.debug("S3 cache evicted: %s", path)
        except OSError as exc:
            logger.warning("Failed to evict %s: %s", path, exc)

    def _fetch_from_s3(self, url: str) -> str:
        """Скачивает объект ``s3://bucket/key`` в локальный кэш и возвращает путь.

        Использует ``S3_ENDPOINT_URL`` (MinIO/S3), ``S3_REGION`` и ``S3_VERIFY``.
        Файл кэшируется в ``S3_CACHE_DIR`` (по умолчанию /tmp/s3-cache) по
        ключу bucket/key, поэтому повторные запросы не бьют по сети.
        """
        parsed = urllib.parse.urlparse(url)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        if not bucket or not key:
            raise ValueError(f"Malformed s3 URL: {url}")

        cache_dir = Path(os.getenv("S3_CACHE_DIR", "/tmp/s3-cache"))
        # bucket/key → безопасный локальный путь (ключи могут содержать '/')
        local_path = cache_dir / bucket / key
        if local_path.is_file():
            # LRU: трогаем mtime, чтобы свежеиспользованный файл не выселился первым.
            try:
                os.utime(local_path, None)
            except OSError:
                pass
            logger.info("S3 cache hit: %s", local_path)
            self._s3_prune_cache(cache_dir)
            return str(local_path)

        import boto3
        from botocore.config import Config

        verify_env = os.getenv("S3_VERIFY", "true").strip().lower()
        verify = verify_env not in ("0", "false", "no", "off")
        endpoint = os.getenv("S3_ENDPOINT_URL") or None
        region = os.getenv("S3_REGION") or None

        logger.info("Downloading s3 object: s3://%s/%s", bucket, key)
        client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=region,
            verify=verify,
            config=Config(
                # MinIO обычно требует path-style адресацию.
                s3={"addressing_style": "path" if endpoint else "auto"},
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )

        local_path.parent.mkdir(parents=True, exist_ok=True)
        # Пишем во временный файл и атомарно переименовываем, чтобы параллельные
        # запросы не увидели недокачанный файл.
        tmp_fd, tmp_name = tempfile.mkstemp(
            dir=str(local_path.parent), suffix=".part"
        )
        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                client.download_fileobj(bucket, key, tmp_file)
            os.replace(tmp_name, local_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.remove(tmp_name)
            raise

        logger.info("S3 object cached at %s", local_path)
        self._s3_prune_cache(cache_dir)
        return str(local_path)

    def get_local_path(self, url: str, *args, **kwargs) -> str:
        logger.info("Received request with uri %s", url)
        # 1. Если это уже локальный файл
        if os.path.exists(url):
            return url

        # 2. Если это объект в S3/MinIO (s3://bucket/key)
        if url.startswith("s3://"):
            return self._fetch_from_s3(url)
        
        # 3. Если пришел старый формат upload (картинка из БД)
        if "/data/upload/" in url:
            # Берем только имя файла (например, b23aa4d0-64be35af68a47-960x650.jpeg)
            filename = url.split("/data/upload/")[-1].split("/")[-1]
            # В старом формате файлы обычно лежат в /ls-media/upload/
            full_path = os.path.join("/ls-media/upload", filename)
            
            if os.path.exists(full_path):
                return full_path

            # А теперь попробуем полный хвостик
            filename = url.split("/data/upload/")[-1]
            full_path = os.path.join("/ls-media/upload", filename)
            
            if os.path.exists(full_path):
                return full_path
            
            # Если не нашли, можно попробовать поискать просто в корне /ls-media
            full_path = os.path.join("/ls-media", filename)
            if os.path.exists(full_path):
                return full_path
            raise FileNotFoundError(f"File not found on PVC: {full_path}")

        # 4. Если пришел новый формат local-files (с доменом или без)
        elif "/data/local-files/" in url:
            # Извлекаем часть после ?d=
            if "?d=" not in url:
                raise ValueError(f"Malformed local-files URL: {url}")
            
            rel_path = urllib.parse.unquote(url.split("?d=")[1])
            
            # В логах видно: d=label-studio/data/media/2f1278ccb80f0f059452de03c7737fc4.jpg
            # Отчекрыживаем префикс label-studio/data/media/ (если он есть)
            # или просто берем имя файла
            filename = os.path.basename(rel_path)
            
            full_path = os.path.join("/ls-media", filename)
            
            if os.path.exists(full_path):
                return full_path
            else:
                raise FileNotFoundError(f"File not found on PVC: {full_path}")

        # 5. На всякий случай, если пришел вообще непонятный формат
        raise ValueError(f"Unsupported URL format: {url}")