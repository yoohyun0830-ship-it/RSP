import numpy as np

# 손목 0번
# 손가락 끝 엄지부터 4, 8, 12, 16, 20번

# 손가락 조합으로 가위·바위·보 판정
# 엄지를 제외한 손가락은 두 관절이 140도를 넘고 손끝이 손목에서 더 멀면 펴진 것으로 판단

# 세관절 사이 b기준으로 각도 계산(x,y 좌표)
# 관절포인트가 4개이면 각도를 두번잼.
def angle(a, b, c):
    v1 = a - b
    v2 = c - b

    # 각도계산
    cosine = np.dot(v1, v2) / (
        np.linalg.norm(v1) *
        np.linalg.norm(v2) + 1e-6
    )
    
    # 결과값 도단위로 반환
    return np.degrees(
        np.arccos(np.clip(cosine, -1, 1))
    )

# 두점 사이의 거리( 손끝, 손목 / 중간관절, 손목 )
def distance(a, b):
    return np.linalg.norm(a - b)

# 제스처 분류 
def classify_gesture(keypoints): # 관절포인트의 좌표 배열
    p = np.array(keypoints, dtype=float) # np로 변환
    
    # 관절 좌표 21쌍이 모두 유한한 값인지 확인
    if p.shape != (21, 2) or not np.isfinite(p).all():
        return "unknown", []

    palm_length = distance(p[0], p[9])  # 손목에서 중지 시작점까지
    if palm_length < 1:  # 두 점이 1픽셀도 떨어져 있지 않으면 판별 중단
        return "unknown", []

    # 펴짐 True, 접힘 False
    fingers = []

    # 엄지 / 검지,중지,약지,새끼 판별기준 분리
    # 엄지: 관절 각도 + 손바닥과의 거리
    thumb = (
        angle(p[2], p[3], p[4]) > 150
        and distance(p[4], p[5]) > palm_length * 0.5
    )

    fingers.append(bool(thumb))

    # 검지, 중지, 약지, 새끼손가락
    for mcp, pip, dip, tip in [
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 16),
        (17, 18, 19, 20)
    ]:
        extended = (
            angle(p[mcp], p[pip], p[dip]) > 140
            and angle(p[pip], p[dip], p[tip]) > 140
            and distance(p[tip], p[0])
                > distance(p[pip], p[0])
        )

        fingers.append(bool(extended))

    thumb, index, middle, ring, pinky = fingers
    if not any(fingers):
        gesture = "rock"

    # 검지·중지 가위는 엄지가 벌어져도 허용하고, 엄지·검지 가위도 인정
    elif index and (middle or thumb) and not (ring or pinky):
        gesture = "scissors"

    # 보를 낼 때 엄지가 손바닥 쪽에 붙어 있을 수 있음
    elif index and middle and ring and pinky:
        gesture = "paper"

    else:
        gesture = "unknown"

    return gesture, fingers
