import os
import cv2
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# YOLO 모델 로드
model = YOLO(os.path.join(BASE_DIR, "best.pt"))

# 웹캠 열기
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("웹캠을 열 수 없습니다.", flush=True)
    exit()

show_boxes = True

while True:
    ret, frame = cap.read()

    if not ret:
        print("프레임을 읽을 수 없습니다.", flush=True)
        break

    # YOLO 추론
    results = model(frame, imgsz=640, verbose=False)

    # 현재 프레임에서 탐지된 클래스 저장
    detected_classes = []

    for result in results:
        for box in result.boxes:

            cls = int(box.cls.item())
            conf = float(box.conf.item())

            detected_classes.append(cls)

            if show_boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                label = f"{cls} ({conf:.2f})"

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

    # 탐지 결과 출력
    if detected_classes:
        print("탐지된 클래스 :", detected_classes, flush=True)

    # 화면 출력
    cv2.imshow("YOLO Detection", frame)

    # q 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()