from __future__ import annotations

import json
import pickle
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ML_FEATURE_NAMES = [
    "area_ratio",
    "mean_value",
    "max_value",
    "mean_saturation",
    "whiteness_ratio",
    "hot_core_ratio",
    "skin_ratio",
    "fill_ratio",
    "circularity",
    "aspect_ratio",
    "edge_touch_ratio",
]


@dataclass
class VisionConfig:
    camera_index: int = 0
    width: int = 640
    height: int = 480
    camera_fps: float = 0.0
    roi_x: float = 0.0
    roi_y: float = 0.0
    roi_w: float = 1.0
    roi_h: float = 1.0
    threshold_percentile: float = 99.2
    min_value: int = 170
    max_adaptive_value: int = 220
    min_area_ratio: float = 0.0008
    max_area_ratio: float = 0.18
    min_whiteness_ratio: float = 0.18
    max_skin_ratio: float = 0.45
    max_edge_touch_ratio: float = 0.45
    deadband_x: float = 0.06
    deadband_y: float = 0.06
    max_step_deg: float = 3.0
    pan_min_deg: float = 20.0
    pan_max_deg: float = 160.0
    tilt_min_deg: float = 20.0
    tilt_max_deg: float = 160.0
    invert_pan: bool = False
    invert_tilt: bool = True
    camera_backend: str = "auto"
    camera_fourcc: str = ""
    camera_buffer_size: int = 1

    @classmethod
    def load(cls, path: str | Path) -> "VisionConfig":
        config_path = Path(path)
        if not config_path.exists():
            return cls()
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        known = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: value for key, value in raw.items() if key in known})

    def save(self, path: str | Path) -> None:
        config_path = Path(path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class VisionResult:
    timestamp: float
    found: bool
    confidence: float
    center_x: float | None
    center_y: float | None
    offset_x: float
    offset_y: float
    area_ratio: float
    mean_value: float
    command_pan_delta: float
    command_tilt_delta: float
    target_pan_deg: float | None = None
    target_tilt_deg: float | None = None
    candidates: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key, value in list(data.items()):
            if isinstance(value, float):
                data[key] = round(value, 4)
        return data


def open_camera(config: VisionConfig) -> cv2.VideoCapture:
    for backend in _camera_backends(config.camera_backend):
        cap = cv2.VideoCapture(config.camera_index, backend) if backend is not None else cv2.VideoCapture(config.camera_index)
        if not cap.isOpened():
            cap.release()
            continue

        if config.camera_fourcc:
            fourcc = cv2.VideoWriter_fourcc(*config.camera_fourcc[:4])
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
        if config.camera_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(config.camera_fps))
        if config.camera_buffer_size > 0:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, config.camera_buffer_size)
        return cap

    raise RuntimeError(f"Cannot open camera index {config.camera_index}")


def _camera_backends(name: str) -> list[int | None]:
    if name == "v4l2":
        return [cv2.CAP_V4L2]
    if name == "dshow":
        return [cv2.CAP_DSHOW]
    if name == "any":
        return [None]
    if sys.platform.startswith("win"):
        return [cv2.CAP_DSHOW, None]
    return [cv2.CAP_V4L2, None]


def scan_cameras(max_index: int = 6) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    for index in range(max_index + 1):
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_V4L2
        cap = cv2.VideoCapture(index, backend)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if ok and frame is not None:
            devices.append(
                {
                    "index": index,
                    "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                }
            )
        cap.release()
    return devices


def load_light_classifier(path: str | Path) -> Any:
    with Path(path).open("rb") as file:
        return pickle.load(file)


def detect_light_spot(
    frame: np.ndarray,
    config: VisionConfig,
    current_pan_deg: float | None = None,
    current_tilt_deg: float | None = None,
    classifier: Any | None = None,
) -> tuple[VisionResult, np.ndarray]:
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = _roi_pixels(config, width, height)
    roi = frame[y0:y1, x0:x1]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    blurred = cv2.GaussianBlur(value, (7, 7), 0)

    percentile_value = float(np.percentile(blurred, config.threshold_percentile))
    adaptive_threshold = int(max(config.min_value, min(config.max_adaptive_value, percentile_value)))
    _, core_mask = cv2.threshold(blurred, adaptive_threshold, 255, cv2.THRESH_BINARY)
    _, candidate_mask = cv2.threshold(blurred, config.min_value, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5, 5), np.uint8)
    core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_OPEN, kernel)
    core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_CLOSE, kernel)
    candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, kernel)
    candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, kernel)

    min_area = max(8.0, config.min_area_ratio * width * height)
    contours = _usable_contours(core_mask, min_area)
    if not contours:
        contours = _usable_contours(candidate_mask, min_area)

    candidates: list[dict[str, Any]] = []
    best: tuple[float, np.ndarray, dict[str, Any]] | None = None
    for contour in contours:
        features = _candidate_features(contour, hsv, value, width, height)
        if not _passes_rule_filter(features, config):
            continue
        model_prob = _predict_light_probability(features, classifier)
        if classifier is not None and model_prob < 0.45:
            continue
        area = features["area"]
        contour_mask = np.zeros(candidate_mask.shape, dtype=np.uint8)
        cv2.drawContours(contour_mask, [contour], -1, 255, -1)
        mean_value = features["mean_value"]
        fill_ratio = features["fill_ratio"]
        score = _rule_score(features) * (0.35 + 0.65 * model_prob)
        features["model_prob"] = model_prob
        features["score"] = score
        candidates.append(_public_candidate(features, x0, y0, width, height))
        if best is None or score > best[0]:
            best = (score, contour, features)
    candidates.sort(key=lambda item: item["score"], reverse=True)

    annotated = frame.copy()
    cv2.rectangle(annotated, (x0, y0), (x1 - 1, y1 - 1), (255, 160, 0), 1)
    cv2.line(annotated, (width // 2, 0), (width // 2, height), (120, 120, 120), 1)
    cv2.line(annotated, (0, height // 2), (width, height // 2), (120, 120, 120), 1)

    if best is None:
        result = VisionResult(
            timestamp=time.time(),
            found=False,
            confidence=0.0,
            center_x=None,
            center_y=None,
            offset_x=0.0,
            offset_y=0.0,
            area_ratio=0.0,
            mean_value=0.0,
            command_pan_delta=0.0,
            command_tilt_delta=0.0,
            candidates=candidates,
        )
        _draw_status(annotated, result)
        return result, annotated

    contour = best[1]
    best_features = best[2]
    moments = cv2.moments(contour)
    if moments["m00"] == 0:
        cx_roi, cy_roi = _contour_center(contour)
    else:
        cx_roi = moments["m10"] / moments["m00"]
        cy_roi = moments["m01"] / moments["m00"]

    cx = float(cx_roi + x0)
    cy = float(cy_roi + y0)
    area = float(best_features["area"])
    area_ratio = area / float(width * height)
    contour_mask = np.zeros(candidate_mask.shape, dtype=np.uint8)
    cv2.drawContours(contour_mask, [contour], -1, 255, -1)
    mean_value = float(best_features["mean_value"])

    offset_x = (cx - width / 2.0) / (width / 2.0)
    offset_y = (cy - height / 2.0) / (height / 2.0)
    pan_delta = _offset_to_step(offset_x, config.deadband_x, config.max_step_deg, config.invert_pan)
    tilt_delta = _offset_to_step(offset_y, config.deadband_y, config.max_step_deg, config.invert_tilt)

    target_pan = None
    target_tilt = None
    if current_pan_deg is not None:
        target_pan = _clamp(current_pan_deg + pan_delta, config.pan_min_deg, config.pan_max_deg)
    if current_tilt_deg is not None:
        target_tilt = _clamp(current_tilt_deg + tilt_delta, config.tilt_min_deg, config.tilt_max_deg)

    confidence = min(1.0, max(0.0, best_features["score"] / max(1.0, width * height * 160.0 * 0.02)))
    result = VisionResult(
        timestamp=time.time(),
        found=True,
        confidence=confidence,
        center_x=cx,
        center_y=cy,
        offset_x=offset_x,
        offset_y=offset_y,
        area_ratio=area_ratio,
        mean_value=mean_value,
        command_pan_delta=pan_delta,
        command_tilt_delta=tilt_delta,
        target_pan_deg=target_pan,
        target_tilt_deg=target_tilt,
        candidates=candidates[:8],
    )

    for candidate in candidates[:8]:
        if candidate["center_x"] is None or candidate["center_y"] is None:
            continue
        cv2.circle(annotated, (int(candidate["center_x"]), int(candidate["center_y"])), 5, (255, 220, 0), 1)

    shifted = contour + np.array([[[x0, y0]]], dtype=contour.dtype)
    cv2.drawContours(annotated, [shifted], -1, (0, 255, 255), 2)
    cv2.circle(annotated, (int(cx), int(cy)), 8, (0, 80, 255), 2)
    cv2.line(annotated, (width // 2, height // 2), (int(cx), int(cy)), (0, 200, 255), 2)
    _draw_status(annotated, result)
    return result, annotated


def calibrate_from_images(image_paths: list[str | Path], base: VisionConfig) -> VisionConfig:
    values: list[np.ndarray] = []
    areas: list[float] = []
    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = _roi_pixels(base, width, height)
        roi = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        value = cv2.GaussianBlur(hsv[:, :, 2], (7, 7), 0)
        values.append(value.reshape(-1))

        bright_threshold = max(150, int(np.percentile(value, 99.5)))
        _, mask = cv2.threshold(value, bright_threshold, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            areas.append(max(cv2.contourArea(c) for c in contours) / float(width * height))

    if not values:
        raise RuntimeError("No readable calibration images")

    all_values = np.concatenate(values)
    p90 = float(np.percentile(all_values, 90.0))
    p99 = float(np.percentile(all_values, 99.0))
    min_value = int(max(120, min(210, (p90 + p99) / 2.0)))

    min_area_ratio = base.min_area_ratio
    if areas:
        min_area_ratio = max(0.0002, min(float(np.median(areas)) * 0.35, 0.02))

    return VisionConfig(
        **{
            **asdict(base),
            "min_value": min_value,
            "min_area_ratio": min_area_ratio,
            "threshold_percentile": 99.2,
        }
    )


def extract_candidate_feature_rows(frame: np.ndarray, config: VisionConfig) -> list[dict[str, float]]:
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = _roi_pixels(config, width, height)
    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    blurred = cv2.GaussianBlur(value, (7, 7), 0)
    _, candidate_mask = cv2.threshold(blurred, config.min_value, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, kernel)
    candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, kernel)
    min_area = max(8.0, config.min_area_ratio * width * height)
    contours = _usable_contours(candidate_mask, min_area)
    rows: list[dict[str, float]] = []
    for contour in contours:
        features = _candidate_features(contour, hsv, value, width, height)
        features["score"] = _rule_score(features)
        rows.append(features)
    rows.sort(key=lambda item: item["score"], reverse=True)
    return rows


def save_frame(frame: np.ndarray, output_dir: str | Path, prefix: str = "sample") -> Path:
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg"
    path = target_dir / name
    cv2.imwrite(str(path), frame)
    return path


def _roi_pixels(config: VisionConfig, width: int, height: int) -> tuple[int, int, int, int]:
    x0 = int(_clamp(config.roi_x, 0.0, 0.95) * width)
    y0 = int(_clamp(config.roi_y, 0.0, 0.95) * height)
    x1 = int(_clamp(config.roi_x + config.roi_w, 0.05, 1.0) * width)
    y1 = int(_clamp(config.roi_y + config.roi_h, 0.05, 1.0) * height)
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def _offset_to_step(offset: float, deadband: float, max_step_deg: float, invert: bool) -> float:
    if abs(offset) < deadband:
        return 0.0
    normalized = (abs(offset) - deadband) / max(1e-6, 1.0 - deadband)
    step = min(max_step_deg, max_step_deg * normalized)
    if offset < 0:
        step = -step
    if invert:
        step = -step
    return step


def _contour_center(contour: np.ndarray) -> tuple[float, float]:
    x, y, w, h = cv2.boundingRect(contour)
    return float(x + w / 2.0), float(y + h / 2.0)


def _usable_contours(mask: np.ndarray, min_area: float) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [contour for contour in contours if cv2.contourArea(contour) >= min_area]


def _candidate_features(
    contour: np.ndarray,
    hsv: np.ndarray,
    value: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> dict[str, float]:
    area = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    contour_mask = np.zeros(value.shape, dtype=np.uint8)
    cv2.drawContours(contour_mask, [contour], -1, 255, -1)

    selected = contour_mask > 0
    hsv_pixels = hsv[selected]
    value_pixels = value[selected]
    saturation_pixels = hsv_pixels[:, 1] if len(hsv_pixels) else np.array([0], dtype=np.uint8)
    hue_pixels = hsv_pixels[:, 0] if len(hsv_pixels) else np.array([0], dtype=np.uint8)

    skin_mask = (
        (((hue_pixels <= 25) | (hue_pixels >= 165)))
        & (saturation_pixels >= 35)
        & (saturation_pixels <= 190)
        & (value_pixels >= 120)
    )
    white_mask = (saturation_pixels <= 70) & (value_pixels >= 190)
    hot_core_mask = value_pixels >= 245

    perimeter = float(cv2.arcLength(contour, True))
    circularity = 0.0 if perimeter <= 0 else float(4.0 * np.pi * area / (perimeter * perimeter))
    bbox_area = max(1.0, float(w * h))
    fill_ratio = area / bbox_area
    aspect_ratio = max(w / max(1.0, h), h / max(1.0, w))
    edge_touch = float(
        (1 if x <= 2 else 0)
        + (1 if y <= 2 else 0)
        + (1 if x + w >= frame_width - 2 else 0)
        + (1 if y + h >= frame_height - 2 else 0)
    ) / 4.0

    return {
        "area": area,
        "area_ratio": area / float(frame_width * frame_height),
        "x": float(x),
        "y": float(y),
        "w": float(w),
        "h": float(h),
        "center_x": float(x + w / 2.0),
        "center_y": float(y + h / 2.0),
        "mean_value": float(np.mean(value_pixels)) if len(value_pixels) else 0.0,
        "max_value": float(np.max(value_pixels)) if len(value_pixels) else 0.0,
        "mean_saturation": float(np.mean(saturation_pixels)) if len(saturation_pixels) else 0.0,
        "whiteness_ratio": float(np.mean(white_mask)) if len(white_mask) else 0.0,
        "hot_core_ratio": float(np.mean(hot_core_mask)) if len(hot_core_mask) else 0.0,
        "skin_ratio": float(np.mean(skin_mask)) if len(skin_mask) else 0.0,
        "fill_ratio": float(fill_ratio),
        "circularity": float(circularity),
        "aspect_ratio": float(aspect_ratio),
        "edge_touch_ratio": edge_touch,
    }


def _passes_rule_filter(features: dict[str, float], config: VisionConfig) -> bool:
    if features["area_ratio"] > config.max_area_ratio:
        return False
    if features["skin_ratio"] > config.max_skin_ratio and features["whiteness_ratio"] < 0.35:
        return False
    if features["whiteness_ratio"] < config.min_whiteness_ratio and features["hot_core_ratio"] < 0.12:
        return False
    if features["edge_touch_ratio"] > config.max_edge_touch_ratio and features["area_ratio"] > 0.04:
        return False
    if features["aspect_ratio"] > 8.0 and features["circularity"] < 0.08:
        return False
    return True


def _rule_score(features: dict[str, float]) -> float:
    light_quality = (
        0.45 * features["whiteness_ratio"]
        + 0.35 * features["hot_core_ratio"]
        + 0.20 * min(1.0, features["mean_value"] / 255.0)
    )
    shape_quality = 0.45 + 0.30 * min(1.0, features["fill_ratio"]) + 0.25 * min(1.0, features["circularity"] * 2.0)
    penalties = (1.0 - 0.85 * features["skin_ratio"]) * (1.0 - 0.35 * features["edge_touch_ratio"])
    return max(0.0, features["area"] * features["mean_value"] * light_quality * shape_quality * penalties)


def _predict_light_probability(features: dict[str, float], classifier: Any | None) -> float:
    if classifier is None:
        return 1.0
    model = classifier.get("model") if isinstance(classifier, dict) else classifier
    feature_names = classifier.get("feature_names", ML_FEATURE_NAMES) if isinstance(classifier, dict) else ML_FEATURE_NAMES
    vector = np.array([[float(features.get(name, 0.0)) for name in feature_names]], dtype=np.float32)
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(vector)[0][1])
    if hasattr(model, "decision_function"):
        score = float(model.decision_function(vector)[0])
        return float(1.0 / (1.0 + np.exp(-score)))
    return float(model.predict(vector)[0])


def _public_candidate(features: dict[str, float], x0: int, y0: int, frame_width: int, frame_height: int) -> dict[str, Any]:
    center_x = features["center_x"] + x0
    center_y = features["center_y"] + y0
    return {
        "center_x": round(center_x, 2),
        "center_y": round(center_y, 2),
        "offset_x": round((center_x - frame_width / 2.0) / (frame_width / 2.0), 4),
        "offset_y": round((center_y - frame_height / 2.0) / (frame_height / 2.0), 4),
        "area_ratio": round(features["area_ratio"], 4),
        "mean_value": round(features["mean_value"], 2),
        "whiteness_ratio": round(features["whiteness_ratio"], 3),
        "skin_ratio": round(features["skin_ratio"], 3),
        "hot_core_ratio": round(features["hot_core_ratio"], 3),
        "model_prob": round(features.get("model_prob", 1.0), 3),
        "score": round(features.get("score", 0.0), 2),
    }


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _draw_status(frame: np.ndarray, result: VisionResult) -> None:
    if result.found:
        text = (
            f"found conf={result.confidence:.2f} "
            f"dx={result.offset_x:+.2f} dy={result.offset_y:+.2f} "
            f"pan={result.command_pan_delta:+.1f} tilt={result.command_tilt_delta:+.1f}"
        )
        color = (0, 255, 0)
    else:
        text = "not found"
        color = (0, 0, 255)
    cv2.putText(frame, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
