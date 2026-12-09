import os
import cv2
from ultralytics import YOLO

# 이 스크립트가 있는 폴더를 기준으로 모든 경로를 잡습니다.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

cap = cv2.VideoCapture(0)
model = YOLO(os.path.join(BASE_DIR, "best.pt"))
show_boxes = True

CLASS_INFO = {
    0: "피부암 전 단계 (Actinic keratosis)",
    1: "아토피 (Atopic Dermatitis)",
    2: "검버섯 (Benign keratosis)",
    3: "피부암 (Squamous cell carcinoma)",
}

# 클래스별 안내 이미지 (reslut 폴더, 스크립트 기준 상대경로)
CLASS_IMAGES = {
    cls: os.path.join(BASE_DIR, "reslut", f"{cls}.png")
    for cls in CLASS_INFO
}

detected = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, imgsz=640, stream=True, verbose=False)

    for result in results:
        for box in result.boxes.cpu().numpy():
            cls = int(box.cls[0])

            if cls in CLASS_INFO:
                label = CLASS_INFO[cls]
                print(f"\n[탐지됨] {label}")

                # 박스 그리기
                if show_boxes:
                    r = box.xyxy[0].astype(int)
                    cv2.rectangle(frame, r[:2], r[2:], (0, 0, 255), 2)
                    cv2.putText(frame, label, (r[0], r[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                # 경로에서 이미지 불러와 출력
                result_img = cv2.imread(CLASS_IMAGES[cls])
                if result_img is not None:
                    cv2.imshow(f"{cls}번 사진 - {label}", result_img)
                else:
                    print(f"이미지를 찾을 수 없습니다: {CLASS_IMAGES[cls]}")
                    cv2.imshow(f"{cls}번 사진 - {label}", frame)

                cv2.waitKey(0)
                detected = True
                break

        if detected:
            break

    if detected:
        break

    cv2.imshow('Frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()