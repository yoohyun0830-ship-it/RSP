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

웹 UI가 지원하는 `gesture`는 `rock`, `paper`, `scissors`입니다. 지원하지 않는 모델 클래스는 원본 클래스명을 전달하여 UI가 재인식을 요청하도록 합니다. 미탐지 시 `gesture`는 `null`이며 `fingers`, `keypoints`, `bbox`는 빈 배열입니다. 실모델의 `inference_ms`는 ONNX Runtime 세션 실행 시간입니다. 좌표는 서버에 전달한 이미지의 픽셀 기준이고, 관절의 세 번째 값은 모델에 따라 포함될 수 있습니다. Mock의 손가락 순서는 엄지, 검지, 중지, 약지, 소지입니다.

## Colab 학습 완료 후 모델 연결

1. 학습한 **Ultralytics YOLO Pose** 체크포인트를 Colab에서 내보냅니다. `imgsz`에는 실제 학습에 사용한 크기를 넣고, NMS-free 설정을 지원하는 버전이라면 원시 출력으로 내보내도록 `end2end=False`를 추가합니다.

   ```python
   from ultralytics import YOLO

   model = YOLO("/content/경로/weights/best.pt")
   model.export(format="onnx", imgsz=640, batch=1, dynamic=False, half=False, nms=False)
   ```

2. `best.onnx`를 `backend/models/best.onnx`에 복사합니다. 커스텀 경로, 점수 반영 기준, 클래스명 매핑은 FastAPI를 실행할 PowerShell에서 설정할 수 있습니다. 아래 클래스명은 예시이며 실제 메타데이터의 문자열로 교체해야 합니다.

   ```powershell
   $env:RPS_MODEL_PATH = 'backend/models/best.onnx'
   $env:RPS_CONFIDENCE = '0.55'
   $env:RPS_GESTURE_MAP = '{"fist":"rock","open":"paper","vsign":"scissors"}'
   ```

3. 모델 등록 후 `Get-RestMethod http://127.0.0.1:8000/model/info`로 상태를 확인합니다. 필요한 경우 디스크의 모델을 직접 검사합니다.

   ```powershell
   .venv\Scripts\python.exe -c "import onnxruntime as ort; s=ort.InferenceSession('backend/models/best.onnx', providers=['CPUExecutionProvider']); print([(t.name, t.shape, t.type) for t in s.get_inputs()]); print([(t.name, t.shape, t.type) for t in s.get_outputs()]); print(s.get_modelmeta().custom_metadata_map)"
   ```

   현재 로더는 고정 FP32 입력 `[1,3,H,W]`, Ultralytics Pose 메타데이터 `task`, `names`, `kpt_shape`, 원시 출력 `[1,4+C+K*D,anchors]`를 요구합니다. `C`는 클래스 수, `K`는 관절 수, `D`는 좌표 차원(2 또는 3)입니다. 다른 텐서 구조나 단일 hand 클래스에 관절 규칙을 적용하는 모델이면 실제 Colab 코드를 기준으로 디코더 또는 동작 판정기를 연결해야 합니다.
4. 손동작별 실제 사진으로 `curl.exe -F "file=@sample.jpg" http://127.0.0.1:8000/predict`를 실행하고, UI 이미지 업로드에서 동일한 동작을 확인합니다. 가위·바위·보, 손이 없는 사진, 낮은 조명, 웹캠 좌우 반전에서 결과와 오버레이를 확인합니다.
5. 관절 번호와 손가락 판정 기준을 학습 데이터 정의나 Colab 추론 코드에서 확인합니다. 기준이 확보되면 `HandModel.predict`에서 산출한 `fingers`와 모델 정보의 `finger_labels`를 연결합니다. 현재 실모델 응답은 빈 `fingers`와 합계 `0`을 반환하며 UI는 이 경우 대시로 표시합니다. 관절 오버레이는 점을 표시합니다.

[Ultralytics Pose 가이드](https://docs.ultralytics.com/tasks/pose) · [Ultralytics ONNX 출력 형식](https://docs.ultralytics.com/integrations/onnx)

## 검증 명령

```powershell
.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

백엔드 테스트는 Mock 계약과 이미지 형식, CORS 및 합성 텐서 디코딩을 확인합니다. 프론트엔드 테스트는 승패 조합 9개, 점수와 연승 집계, 재인식 조건, 오버레이 좌표 계산을 확인합니다.
