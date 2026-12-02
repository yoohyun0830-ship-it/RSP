from pathlib import Path

import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from threading import Lock

from .handpoint import classify_gesture

app = FastAPI()

# CORSMiddleware : 프론트-API 서버 다르면 사용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"], # HTTP 메소드 모두허용
    allow_headers=["*"], # 커스텀헤더
)

# 전이학습 모델 로드
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best.onnx"
CONFIDENCE_THRESHOLD = 0.5
FINGER_LABELS = ["엄지", "검지", "중지", "약지", "새끼손가락"]
model = YOLO(str(MODEL_PATH), task="pose") if MODEL_PATH.is_file() else None

# 모델 락
model_lock = Lock()


@app.get("/api/model/info")
def model_info():
    return {
        "model_status": "ready" if model is not None else "missing",
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "finger_labels": FINGER_LABELS,
    }


@app.post("/api/gesture")
def detect_gesture(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "ONNX 모델 파일이 없습니다.")

    # 이미지 사이즈 확인
    max_bytes = 5 * 1024 * 1024
    contents = file.file.read(max_bytes + 1)

    if len(contents) > max_bytes:
        raise HTTPException(413, "Image too large")

    # openCV : 이미지 처리 도구
    # YOLO : openCV가 처리한 데이터 탐지
    
    # bytes -> Numpy (openCV는 Numpy받는다.)
    image = cv2.imdecode(
        np.frombuffer(contents, np.uint8),
        cv2.IMREAD_COLOR # 컬러(RGB)
    ) if contents else None

    if image is None:
        raise HTTPException(400, "Invalid image")

    # YOLO 손 관절 탐지
    # 모델이 요청1개 씩 처리하도록함
    with model_lock:
        result = model.predict(
            image,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=640,
            verbose=False
        )[0]

    # 손이 탐지되지 않은 경우
    if result.keypoints is None or len(result.keypoints) == 0:
        return {
            "detected": False,
            "gesture": "unknown",
            "keypoints": []
        }

    # 신뢰도가 가장 높은 손 하나 선택
    idx = int(result.boxes.conf.argmax().item())

    keypoints = (
        result.keypoints.xy[idx]
        .cpu()
        .numpy()
    )

    confidence = float(
        result.boxes.conf[idx].item()
    )

    # 관절 신뢰도 확인
    kp_conf = result.keypoints.conf

    if kp_conf is not None and (
        kp_conf[idx] < 0.5
    ).any().item():
        gesture, fingers = "unknown", []

    else:
        gesture, fingers = classify_gesture(keypoints)

    return {
        "detected": True,
        "gesture": gesture,
        "fingers": fingers,
        "finger_count": sum(fingers),
        "confidence": round(confidence, 4),
        "keypoints": keypoints.tolist(),
        "bbox": result.boxes.xyxy[idx].cpu().tolist(),
        "inference_ms": result.speed["inference"]
    }
