"""Análise de vídeo clínico canino — Smart VET, Fase 4.

YOLOv8 localiza o cão, as pessoas e os objetos; ViTPose (AP-10K) estima a pose
do cão. O OpenPose, sugerido no enunciado, só reconhece o corpo humano; por isso
a análise postural usa um modelo equivalente treinado em animais.

As dependências são opcionais (requirements-video.txt) e os modelos são
carregados no primeiro uso, para não pesar no startup da API.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import shutil
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from huggingface_hub import hf_hub_download
from starlette.concurrency import run_in_threadpool

import video_analysis as va
from core import BASE_DIR, logger, require_api_key, settings

router = APIRouter(tags=["Análise de Vídeo"])

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv", ".m4v"}
MAX_WIDTH = 1280
POSE_REPO = "JunkyByte/easy_ViTPose"
POSE_FILE = "onnx/ap10k/vitpose-s-ap10k.onnx"
POSE_REVISION = "e83805274e89428969355ec4afffcbc413e79188"

PERSON, DOG = 0, 16
CRITICAL_OBJECTS = {39: "garrafa", 41: "copo", 43: "faca", 67: "celular", 76: "tesoura"}
SEVERITY_BGR = {"baixo": (160, 160, 60), "medio": (0, 165, 255), "alto": (40, 40, 220)}


class VideoError(ValueError):
    """Vídeo ou parâmetro inválido: a mensagem pode ser mostrada ao usuário."""


def _storage(*parts: str) -> Path:
    root = Path(os.getenv("STORAGE_DIR", "storage"))
    path = (root if root.is_absolute() else BASE_DIR / root).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def video_dependencies_available() -> bool:
    return all(importlib.util.find_spec(name) for name in ("cv2", "ultralytics", "onnxruntime"))


# =========================================================
# LEITURA DO VÍDEO
# =========================================================
def iter_frames(path: Path) -> Iterator[tuple[float, np.ndarray]]:
    """Amostra o vídeo em video_target_fps, até video_max_seconds."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not 1 <= fps <= 240:
            raise VideoError("Não foi possível ler o vídeo. Converta para MP4 com taxa de quadros constante.")
        next_time, index, failures = 0.0, -1, 0
        while failures <= 2 * fps:  # quadros vazios isolados não encerram a leitura
            index += 1
            t = index / fps
            if t >= settings.video_max_seconds:
                break
            if not capture.grab():
                failures += 1
                continue
            failures = 0
            if t + 1e-6 < next_time:
                continue
            ok, image = capture.retrieve()
            if not ok:
                continue
            next_time = max(next_time + 1 / settings.video_target_fps, t)
            if image.shape[1] > MAX_WIDTH:
                scale = MAX_WIDTH / image.shape[1]
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield t, image
    finally:
        capture.release()


def video_duration(path: Path) -> float:
    import cv2

    capture = cv2.VideoCapture(str(path))
    fps, count = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
    capture.release()
    return max(count / fps, 0.0) if fps > 0 else 0.0


class SceneTracker:
    """Detecta cortes de cena e estima o deslocamento da câmera."""

    WIDTH = 320

    def __init__(self) -> None:
        self.segment = 0
        self.gray = self.thumb = None

    def update(self, image: np.ndarray, subjects: list[va.Box]) -> tuple[int, tuple[float, float]]:
        import cv2

        scale = self.WIDTH / image.shape[1]
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
        shift = (0.0, 0.0)
        if self.gray is not None:
            if self._is_cut(self.thumb, thumb):
                self.segment += 1
            else:
                # O fundo (fora do cão e das pessoas) indica o movimento da câmera.
                mask = np.full(gray.shape, 255, np.uint8)
                for box in subjects:
                    x1, y1, x2, y2 = (max(0, int(v * scale)) for v in box)
                    mask[y1:y2, x1:x2] = 0
                points = cv2.goodFeaturesToTrack(self.gray, 150, 0.01, 7, mask=mask)
                if points is not None and len(points) >= 8:
                    moved, found, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, points, None)
                    delta = (moved - points).reshape(-1, 2)[found.ravel() == 1]
                    if len(delta) >= 8:
                        shift = tuple(float(v) / scale for v in np.median(delta, axis=0))
        self.gray, self.thumb = gray, thumb
        return self.segment, shift

    @staticmethod
    def _is_cut(before: np.ndarray, after: np.ndarray) -> bool:
        """Corte seco (imagem sem correlação) ou transição por escurecimento."""
        mean_a, mean_b = float(before.mean()), float(after.mean())
        a, b = before - mean_a, after - mean_b
        similarity = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
        return similarity < 0.65 or abs(mean_a - mean_b) > 25 or (mean_b < 10 <= mean_a)


# =========================================================
# MODELOS
# =========================================================
class VideoModels:
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self) -> None:
        import onnxruntime
        from ultralytics import YOLO

        self.detector = YOLO(settings.video_yolo_weights or str(_storage("models") / "yolov8s.pt"))
        pose_path = settings.video_pose_weights or hf_hub_download(
            repo_id=POSE_REPO, filename=POSE_FILE, revision=POSE_REVISION)
        options = onnxruntime.SessionOptions()
        # Sem isso, as threads ociosas do onnxruntime disputam CPU com o YOLOv8.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.pose = onnxruntime.InferenceSession(pose_path, options, providers=["CPUExecutionProvider"])
        self.pose_input = self.pose.get_inputs()[0].name

    def detect(self, image: np.ndarray) -> tuple[list[va.Dog], list[va.Box], list[tuple[str, float, va.Box]]]:
        result = self.detector.predict(
            image, conf=0.2, classes=[PERSON, DOG, *CRITICAL_OBJECTS], verbose=False)[0]
        dogs, persons, objects = [], [], []
        for cls, conf, xyxy in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()):
            box = tuple(xyxy)
            if cls == DOG:
                dogs.append(va.Dog(box, conf))
            elif cls == PERSON:
                if conf >= 0.4:
                    persons.append(box)
            elif conf >= 0.45:  # objetos pequenos geram mais falsos positivos
                objects.append((CRITICAL_OBJECTS[int(cls)], conf, box))
        dogs = sorted(dogs, key=lambda d: -va.body_length(d.box))[:3]
        return dogs, persons, objects

    def estimate_pose(self, image: np.ndarray, dogs: list[va.Dog]) -> None:
        import cv2

        if not dogs:
            return
        crops, boxes = [], []
        for dog in dogs:
            cx, cy = va.center(dog.box)
            w, h = (dog.box[2] - dog.box[0]) * 1.25, (dog.box[3] - dog.box[1]) * 1.25
            w, h = max(w, h * 0.75), max(h, w / 0.75)  # proporção 192x256 do modelo
            left, top, scale = cx - w / 2, cy - h / 2, 192 / w
            matrix = np.array([[scale, 0, -left * scale], [0, scale, -top * scale]], np.float32)
            crop = cv2.cvtColor(cv2.warpAffine(image, matrix, (192, 256)), cv2.COLOR_BGR2RGB)
            crops.append(((crop.astype(np.float32) / 255 - self.MEAN) / self.STD).transpose(2, 0, 1))
            boxes.append((left, top, w, h))
        heatmaps = self.pose.run(None, {self.pose_input: np.stack(crops)})[0]
        for dog, maps, (left, top, w, h) in zip(dogs, heatmaps, boxes):
            rows, cols = maps.shape[1:]
            keypoints = np.zeros((17, 3), np.float32)
            for k, heat in enumerate(maps):
                y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
                fx, fy = float(x), float(y)
                if 0 < x < cols - 1 and 0 < y < rows - 1:  # refinamento subpixel
                    fx += 0.25 * np.sign(heat[y, x + 1] - heat[y, x - 1])
                    fy += 0.25 * np.sign(heat[y + 1, x] - heat[y - 1, x])
                keypoints[k] = (left + (fx + 0.5) / cols * w, top + (fy + 0.5) / rows * h, heat[y, x])
            dog.keypoints = keypoints


# =========================================================
# SERVIÇO
# =========================================================
class VideoService:
    def __init__(self) -> None:
        self.models: Optional[VideoModels] = None
        self.lock = threading.Lock()  # uma análise por vez: CPU e memória limitadas

    def analyze(self, path: Path, filename: str, procedure: str,
                critical_area: Optional[va.Box] = None) -> dict[str, Any]:
        with self.lock:
            if self.models is None:
                logger.info("Loading video models...")
                self.models = VideoModels()
            return self._analyze(path, filename, procedure, critical_area)

    def _analyze(self, path, filename, procedure, critical_area) -> dict[str, Any]:
        """path precisa estar em uma pasta temporária: os quadros amostrados ficam ao lado."""
        import cv2

        scene, frames = SceneTracker(), []
        for t, image in iter_frames(path):
            dogs, persons, objects = self.models.detect(image)
            self.models.estimate_pose(image, dogs)
            segment, shift = scene.update(image, [d.box for d in dogs] + persons)
            cv2.imwrite(str(path.parent / f"{len(frames):05d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            frames.append(va.Frame(t, segment, dogs, persons, objects, shift, (image.shape[1], image.shape[0])))
        if len(frames) < 5:
            raise VideoError("O vídeo é curto demais ou não contém quadros legíveis.")

        result = va.analyze(frames, procedure, critical_area)
        internal = {key: result.pop(key) for key in ("_patient", "_areas", "_postures")}
        interpretation = va.build_interpretation(result, procedure)
        analysis_id = uuid.uuid4().hex
        duration = video_duration(path)
        alert = result["risk_level"] == "alto"
        report = {
            "success": True,
            "title": (("ALERTA DE RISCO ALTO — " if alert else "") +
                      f"Vídeo de {va.PROCEDURES[procedure].lower()}: {interpretation['summary']}"),
            "analysis_id": analysis_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "filename": Path(filename).name[:120],
            "procedure": procedure,
            "alert": alert,
            "video": {
                "duration_seconds": round(duration, 1),
                "analyzed_seconds": round(frames[-1].t, 1),
                "analyzed_frames": len(frames),
                "truncated": duration > settings.video_max_seconds,
            },
            **result,
            "interpretation": interpretation,
        }
        folder = _storage("videos", analysis_id)
        try:
            images = self._render(path, frames, report, internal, folder / "annotated.webm")
            (folder / "report.html").write_text(va.build_html_report(report, images), encoding="utf-8")
            (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return report

    @staticmethod
    def _render(path: Path, frames: list[va.Frame], report: dict[str, Any],
                internal: dict[str, Any], target: Path) -> dict[int, str]:
        """Grava o vídeo anotado e um quadro de evidência por evento."""
        import cv2

        events = report["events"]
        evidence: dict[int, list[int]] = {}
        times = np.array([f.t for f in frames])
        for number, event in enumerate(events[:20]):
            middle = (event["start_seconds"] + event["end_seconds"]) / 2
            distance = np.abs(times - middle)
            if "object" in event["metrics"]:  # escolhe um quadro em que o objeto foi visto
                seen = [any(o[0] == event["metrics"]["object"] for o in f.objects) for f in frames]
                distance = np.where(seen, distance, np.inf)
            evidence.setdefault(int(np.argmin(distance)), []).append(number)

        writer = None
        images: dict[int, str] = {}
        scale = min(1.0, 960 / frames[0].size[0])
        size = tuple(int(v * scale) // 2 * 2 for v in frames[0].size)
        try:
            for index, frame in enumerate(frames):
                image = cv2.imread(str(path.parent / f"{index:05d}.jpg"))
                _draw(image, frame, internal["_patient"][index],
                      internal["_areas"][index] if internal["_areas"] else None,
                      [e for e in events if e["start_seconds"] - 0.05 <= frame.t <= e["end_seconds"] + 0.5])
                if writer is None:
                    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"VP80"),
                                             settings.video_target_fps, size)
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                writer.write(image)
                if index in evidence:
                    ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        encoded = base64.b64encode(jpeg.tobytes()).decode("ascii")
                        images.update({number: encoded for number in evidence[index]})
        finally:
            if writer is not None:
                writer.release()
        return images


def _draw(image, frame: va.Frame, patient: Optional[va.Dog], area: Optional[va.Box], active: list[dict]) -> None:
    import cv2
    import unicodedata

    def rect(box, color, label):
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text(label, (x1 + 4, max(18, y1 - 6)), color)

    def text(value, origin, color):
        value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()  # fonte sem acentos
        cv2.putText(image, value, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, value, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    for box in frame.persons:
        rect(box, (200, 200, 200), "pessoa")
    for label, _, box in frame.objects:
        rect(box, (0, 165, 255), label)
    if area:
        rect(area, (220, 120, 220), "area critica")
    if patient:
        rect(patient.box, (120, 220, 80), "paciente")
        if patient.keypoints is not None:
            minimum = va.Thresholds().keypoint_confidence
            for a, b in va.SKELETON:
                pa, pb = patient.keypoints[a], patient.keypoints[b]
                if min(pa[2], pb[2]) >= minimum:
                    cv2.line(image, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (255, 200, 0), 2, cv2.LINE_AA)
            for x, y, conf in patient.keypoints:
                if conf >= minimum:
                    cv2.circle(image, (int(x), int(y)), 3, (0, 255, 255), -1, cv2.LINE_AA)
    for row, event in enumerate(active[:4]):
        text(f"{event['label']} ({va.SEVERITY_LABEL[event['severity']]})", (10, image.shape[0] - 14 - 22 * row),
             SEVERITY_BGR[event["severity"]])


video_service = VideoService()


# =========================================================
# ROTAS
# =========================================================
def parse_area(value: str) -> Optional[va.Box]:
    """'x1,y1,x2,y2' em porcentagem do quadro."""
    if not value.strip():
        return None
    try:
        x1, y1, x2, y2 = (float(v) / 100 for v in value.split(","))
    except ValueError:
        raise VideoError("Área crítica inválida: informe x1,y1,x2,y2 em porcentagem.") from None
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise VideoError("Área crítica inválida: use valores de 0 a 100, com x1 < x2 e y1 < y2.")
    return (x1, y1, x2, y2)


def _save_upload(file: UploadFile, target: Path) -> None:
    total = 0
    with target.open("wb") as output:
        while chunk := file.file.read(1024 * 1024):
            total += len(chunk)
            if total > settings.max_video_bytes:
                raise HTTPException(413, f"O vídeo excede {settings.max_video_bytes // 1024 ** 2} MB.")
            output.write(chunk)


@router.post("/predict/video", dependencies=[Depends(require_api_key)])
async def predict_video(
    file: UploadFile = File(...),
    procedure: str = Form("fisioterapia"),
    critical_area: str = Form("", description="x1,y1,x2,y2 em % do quadro. Vazio: entorno do paciente."),
) -> dict[str, Any]:
    if not video_dependencies_available():
        raise HTTPException(503, "Análise de vídeo não instalada: execute pip install -r requirements-video.txt.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise HTTPException(415, "Formato não suportado. Use MP4, MOV, AVI, MKV, WEBM ou OGV.")
    if procedure not in va.PROCEDURES:
        raise HTTPException(422, "Procedimento inválido: use fisioterapia ou cirurgia.")
    with tempfile.TemporaryDirectory(prefix="smartvet-video-") as folder:
        path = Path(folder) / f"video{suffix}"
        try:
            area = parse_area(critical_area)
            await run_in_threadpool(_save_upload, file, path)
            return await run_in_threadpool(
                video_service.analyze, path, file.filename or path.name, procedure, area)
        except VideoError as exc:
            raise HTTPException(422, str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Video analysis failed.")
            raise HTTPException(500, "Erro ao processar o vídeo.") from exc
        finally:
            await file.close()


def _artifact(analysis_id: uuid.UUID, name: str, media_type: str) -> FileResponse:
    path = _storage("videos") / analysis_id.hex / name
    if not path.is_file():
        raise HTTPException(404, "Análise não encontrada.")
    return FileResponse(path, media_type=media_type, filename=f"smartvet_{analysis_id.hex[:8]}_{name}")


@router.get("/predict/video/{analysis_id}/report", dependencies=[Depends(require_api_key)])
def video_report(analysis_id: uuid.UUID) -> FileResponse:
    return _artifact(analysis_id, "report.html", "text/html")


@router.get("/predict/video/{analysis_id}/annotated", dependencies=[Depends(require_api_key)])
def video_annotated(analysis_id: uuid.UUID) -> FileResponse:
    return _artifact(analysis_id, "annotated.webm", "video/webm")
