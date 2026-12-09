from ultralytics import YOLO
import cv2
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 모델 불러오기
model = YOLO(os.path.join(BASE_DIR, "best.pt"))

# 테스트 이미지: 인자로 받고, 없으면 같은 폴더의 test.jpg 사용
img_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "test.jpg")
image = cv2.imread(img_path)

# 예측
results = model(image, conf=0.01)

# 결과 출력
for result in results:
    print("클래스 이름:", model.names)
    print("탐지 개수:", len(result.boxes))

    for box in result.boxes:
        cls = int(box.cls)
        conf = float(box.conf)

        print(f"클래스 번호 : {cls}")
        print(f"클래스 이름 : {model.names[cls]}")
        print(f"신뢰도 : {conf:.4f}")

# 결과 이미지 저장
results[0].save(filename=os.path.join(BASE_DIR, "result.jpg"))

print("result.jpg 저장 완료")