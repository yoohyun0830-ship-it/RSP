import logging
from contextlib import asynccontextmanager
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import FINGER_LABELS, MAX_IMAGE_BYTES, MODEL_PATH, THRESHOLD
from .services.inference import HandModel, mock_prediction


@asynccontextmanager
async def lifespan(app):
    app.state.model = None
    app.state.model_status = "missing"
    if MODEL_PATH.is_file():
        try:
            app.state.model = HandModel(MODEL_PATH)
            app.state.model_status = "ready"
        except Exception:
            logging.exception("ONNX model load failed")
            app.state.model_status = "error"
    yield


app = FastAPI(title="AI RPS BATTLE", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class Prediction(BaseModel):
    detected: bool
    gesture: str | None
    fingers: list[int]
    finger_count: int
    confidence: float
    keypoints: list[list[float]]
    bbox: list[float]
    inference_ms: float


@app.get("/health")
def health():
    return {"status": "ok", "model_status": app.state.model_status}


@app.get("/model/info")
def model_info():
    model = app.state.model
    return {
        "model_status": app.state.model_status,
        "model_file": MODEL_PATH.name,
        "confidence_threshold": THRESHOLD,
        "mock_available": True,
        "mock_finger_labels": FINGER_LABELS,
        **(model.info() if model else {}),
    }


@app.post("/predict", response_model=Prediction)
def predict(
    file: UploadFile | None = File(None),
    mock: bool = Form(False),
    mock_gesture: Literal["rock", "paper", "scissors", "none"] = Form("rock"),
):
    model = app.state.model
    if not mock and model is None:
        raise HTTPException(503, "ONNX 모델을 사용할 수 없습니다.")
    if file is None:
        if mock:
            return mock_prediction(mock_gesture, 640, 480)
        raise HTTPException(422, "이미지 파일이 필요합니다.")

    data = file.file.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "이미지는 8 MiB 이하여야 합니다.")
    try:
        # The browser also renders encoded pixels without EXIF rotation.
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if data else None
    except cv2.error:
        image = None
    if image is None:
        raise HTTPException(415, "이미지를 읽을 수 없습니다.")
    if mock:
        height, width = image.shape[:2]
        return mock_prediction(mock_gesture, width, height)
    try:
        return model.predict(image)
    except Exception as exc:
        logging.exception("ONNX inference failed")
        raise HTTPException(500, "모델 추론 중 오류가 발생했습니다.") from exc

