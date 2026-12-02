# AI RPS BATTLE

React 화면에서 웹캠 프레임이나 업로드 이미지를 보내면 FastAPI가 YOLO 포즈 모델로 손 관절을 찾고 가위·바위·보를 판별합니다.

## 로컬 실행

프로젝트 루트에서 API 서버를 실행합니다.

```powershell
python -m pip install -r back/requirements.txt
python -m uvicorn back.main:app --host 127.0.0.1 --port 8000
```

다른 터미널에서 React 개발 서버를 실행합니다.

```powershell
cd frontend
npm install
npm run dev
```

브라우저에서 http://localhost:5173 을 엽니다. Vite는 `/api` 요청을 FastAPI 서버로 전달합니다. API 문서는 http://127.0.0.1:8000/docs 에서 볼 수 있습니다.

## 모델과 API

모델 파일은 `back/models/best.onnx`에 둡니다. 새 모델을 준비할 때는 손 관절 21개를 출력하는 Ultralytics 포즈 모델을 `yolo export model=best.pt format=onnx imgsz=640`으로 내보냅니다. 관절 순서는 `back/handpoint.py`의 판별 규칙과 일치해야 합니다.

- `GET /api/model/info`는 모델 파일 상태와 손가락 라벨을 반환합니다.
- `POST /api/gesture`는 폼 필드 `file`로 최대 5 MiB의 이미지를 받습니다.

프런트엔드 테스트와 빌드는 `frontend`에서 `npm test`와 `npm run build`로 실행합니다.
