# AI RPS BATTLE

웹캠 손동작으로 컴퓨터와 대결하는 React/Vite 게임입니다. FastAPI는 ONNX Runtime으로 모델을 실행하고 OpenCV로 이미지를 처리합니다. 점수와 기록은 현재 브라우저 세션의 화면 상태로 관리합니다.

## Windows에서 실행

Python 3.12와 Node.js 22.12 이상을 준비합니다. 저장소 루트를 기준으로 PowerShell 터미널 두 개에서 실행합니다.

**백엔드**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**프론트엔드**

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
```

브라우저에서 `http://localhost:5173`을 엽니다. Vite 개발 프록시는 `/api` 요청을 `http://127.0.0.1:8000`으로 전달합니다. 별도 주소를 사용하려면 `frontend/.env.local`에 `VITE_API_URL=http://127.0.0.1:8000`을 설정하고 Vite를 재시작하세요. API 문서는 `http://127.0.0.1:8000/docs`에서 확인할 수 있습니다.

- 기본 대결과 5라운드에서는 카메라를 켜고 게임을 시작합니다. 미탐지, 기준 미달, 미지원 동작은 재시도를 안내하며 라운드 수와 점수는 유지됩니다. 5라운드 대결은 유효한 결과 다섯 번으로 종료됩니다.
- 연습 모드에서 카메라를 켜면 주기적으로 분석합니다. 이미지 업로드는 점수와 무관한 단일 분석이며, 연습 모드에서는 업로드 미리보기 아래의 실시간 연습 재개 버튼을 누르면 카메라 분석을 다시 시작합니다.
- 모델 없이 실행하려면 **Mock 테스트**에서 바위, 보, 가위 또는 미탐지를 선택하고 게임을 시작합니다. 카메라 없이 플레이할 수 있으며, 이미지 업로드도 Mock 데이터로 확인할 수 있습니다.

## API

| 메서드와 경로 | 요청 및 응답 |
| --- | --- |
| GET /health | 서버 상태와 `model_status` (`ready`, `missing`, `error`) |
| GET /model/info | 모델 상태, 파일명, 신뢰도 기준, Mock 손가락 레이블과 모델이 로드되면 입력·출력 텐서 및 클래스, 관절 배열 크기 |
| POST /predict | `multipart/form-data`, 이미지 필드 `file` (최대 8 MiB). Mock은 `mock=true`와 선택적 `mock_gesture=rock\|paper\|scissors\|none`을 전송하며 이미지 생략 가능 |

예측 응답의 여덟 필드는 실모델과 Mock이 공유합니다.

```json
{
  "detected": true,
  "gesture": "scissors",
  "fingers": [0, 1, 1, 0, 0],
  "finger_count": 2,
  "confidence": 0.97,
  "keypoints": [[100, 120], [145, 80]],
  "bbox": [72, 52, 174, 166],
  "inference_ms": 4.2
}
```

점수에 반영되는 `gesture`는 `rock`, `paper`, `scissors`입니다. 손은 감지됐지만 관절 신뢰도가 낮거나 자세를 판별할 수 없으면 `unknown`을 반환합니다. 미탐지 시 `gesture`는 `null`이며 `fingers`, `keypoints`, `bbox`는 빈 배열입니다. 실모델의 `inference_ms`는 ONNX Runtime 세션 실행 시간입니다. `confidence`는 손 객체 탐지 신뢰도입니다. 관절 좌표와 `bbox`는 전송한 이미지의 픽셀 기준이고, 이 모델은 관절을 `[x, y]` 배열로 반환합니다. 실제 모델과 Mock의 손가락 순서는 엄지, 검지, 중지, 약지, 소지입니다.

## 실제 모델로 게임 실행

프로젝트의 `back/models/best.onnx`는 **Ultralytics YOLO11n Pose** 모델입니다. 입력 `images`는 FP32 `[1, 3, 640, 640]`이며, 출력 `output0`은 FP32 `[1, 68, 8400]`입니다. `68`은 박스 4개 값, 클래스 점수 1개, 관절 21개 × 3값으로 구성됩니다. 클래스 순서는 `0: hand`이며, 이 모델의 가위·바위·보 판별은 `back/handpoint.py`에서 수행합니다.

1. 위 실행 명령으로 서버를 시작하고 `Get-RestMethod http://127.0.0.1:8000/model/info`에서 `model_status: ready`를 확인합니다. 서버는 `RPS_MODEL_PATH`, `backend/models/best.onnx`(파일이 있는 경우), `back/models/best.onnx` 순서로 경로를 선택합니다.
2. 브라우저에서 **기본 대결 → 카메라 켜기 → 게임 시작**을 선택합니다. 손바닥을 카메라 쪽으로 향하게 하고 손목과 손끝이 화면 안에 오도록 한 뒤 카운트다운이 끝날 때까지 자세를 유지합니다.
3. 실제 사진은 UI의 **이미지 업로드** 또는 `curl.exe -F "file=@sample.jpg" http://127.0.0.1:8000/predict`로 확인합니다. Mock 경로는 **Mock 테스트**에서 별도로 선택할 수 있습니다.

손 객체 신뢰도가 0.25 미만이면 미탐지로 처리하고, 21개 관절 모두 신뢰도 0.5 이상일 때 자세를 판별합니다. 라운드 반영 기준은 기본 0.55이며 `RPS_CONFIDENCE`로 변경할 수 있습니다. 이 값을 0.25보다 낮추면 손 객체의 최소 감지 기준도 같은 값으로 낮아집니다.

모델을 교체할 때는 학습된 체크포인트를 Colab에서 `YOLO("경로/best.pt").export(format="onnx", imgsz=640, batch=1, dynamic=False, half=False, nms=False)`로 내보냅니다. 단일 `hand` 클래스에서 기존 판정기를 사용하려면 `kpt_names` 메타데이터의 순서도 일치해야 합니다.

[Ultralytics Pose 가이드](https://docs.ultralytics.com/tasks/pose) · [Ultralytics ONNX 출력 형식](https://docs.ultralytics.com/integrations/onnx)

## 검증 명령

```powershell
.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

백엔드 테스트는 Mock 계약과 이미지 형식, CORS 및 합성 텐서 디코딩을 확인합니다. 프론트엔드 테스트는 승패 조합 9개, 점수와 연승 집계, 재인식 조건, 오버레이 좌표 계산을 확인합니다.
