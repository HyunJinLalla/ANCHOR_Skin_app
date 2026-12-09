# 피부 판별 AI (Skin Lesion Detection)

사진 속 피부 병변을 4가지 질환 중 하나로 판별하는 YOLO 기반 데모입니다.
우송대 앵커 경진대회 출품용으로, 팀원이 각자 컴퓨터에서 받아 바로 시연할 수 있도록 정리했습니다.

판별하는 4가지 질환:

| 번호 | 질환 (영문) | 설명 |
|---|---|---|
| 0 | 광선각화증 (Actinic keratosis) | 자외선 노출로 생기는 피부암 전 단계(전암성) 병변 |
| 1 | 아토피 (Atopic Dermatitis) | 염증성 피부 질환 |
| 2 | 검버섯 (Benign keratosis) | 양성 색소 질환 |
| 3 | 피부암 (Squamous cell carcinoma) | 악성 피부암(편평세포암) |

---

## 1. 설치

Python 3.9 이상이 필요합니다. 저장소를 받은 뒤 폴더 안에서:

```bash
pip install -r requirements.txt
```

> `ultralytics`가 PyTorch 등 필요한 패키지를 함께 설치하므로, 설치에 몇 분 걸릴 수 있습니다.
> 인터넷은 설치할 때만 필요하고, 실행(추론)할 때는 필요 없습니다.

---

## 2. 실행 (시연)

모든 스크립트는 자기 폴더 기준으로 동작하므로, 저장소 폴더 안에서 실행하면 됩니다.
학습된 모델(`best.pt`)이 함께 들어 있어 바로 추론할 수 있습니다. (재학습 불필요)

### 사진 한 장 판별 — `test2.py`
웹캠 없이 이미지 파일로 바로 확인하는 가장 간단한 방법입니다.

```bash
python3 test2.py                 # 폴더 안의 test.jpg 사용
python3 test2.py 내사진.jpg       # 원하는 이미지 지정
```
판별 결과가 터미널에 출력되고, 박스가 그려진 `result.jpg`가 저장됩니다.

### 웹캠 실시간 판별 — `detect.py`
웹캠에서 병변이 탐지되면, 해당 질환의 안내 이미지(`reslut/` 폴더)를 띄웁니다.

```bash
python3 detect.py
```
종료하려면 창에서 `q` 키를 누르세요.

### 웹캠 박스 표시 — `test.py`
웹캠 화면에 탐지 박스만 실시간으로 그려 줍니다.

```bash
python3 test.py
```

> 웹캠 스크립트(`detect.py`, `test.py`)는 화면 창을 띄우므로 데스크톱 환경에서 실행하세요.

---

## 3. 모델 성능

현재 모델은 30 epoch으로 학습했으며, 검증셋(85장) 기준 성능은 다음과 같습니다.
(mAP50은 0~1 사이 값으로, 높을수록 정확합니다.)

| 질환 | 정밀도(P) | 재현율(R) | mAP50 |
|---|---|---|---|
| **피부암 (Squamous cell carcinoma)** | 0.856 | 0.795 | **0.916** |
| 검버섯 (Benign keratosis) | 0.689 | 0.789 | 0.692 |
| 광선각화증 (Actinic keratosis) | 0.676 | 0.273 | 0.454 |
| 아토피 (Atopic Dermatitis) | 0.291 | 0.071 | 0.236 |
| **전체 (all)** | **0.628** | **0.482** | **0.575** |

- 가장 위험한 **피부암을 가장 정확하게(mAP50 0.916)** 판별합니다.
- 아토피는 현재 데이터·학습량 기준으로 정확도가 낮은 편이며, 데이터 보강과 추가 학습으로 개선 예정입니다.

---

## 4. 파일 구성

```
├── detect.py          # 웹캠 실시간 판별 + 질환 안내 이미지 표시
├── test.py            # 웹캠 박스 표시
├── test2.py           # 사진 한 장 판별 → result.jpg 저장
├── train.py           # (선택) 재학습 스크립트
├── data.yaml          # 데이터셋/클래스 정의
├── best.pt            # 학습된 모델 (바로 추론 가능)
├── yolo26n.pt         # 재학습용 베이스 모델
├── test.jpg           # 예시 테스트 이미지
├── reslut/            # 질환별 안내 이미지 (0~3.png)
├── dataset_v2.zip     # (선택) 재학습용 데이터셋
├── requirements.txt
└── README.md
```

---

## 5. (선택) 재학습

데이터를 더 모으거나 성능을 높이고 싶을 때만 하면 됩니다. 시연에는 필요 없습니다.

1. `dataset_v2.zip`의 압축을 풀어 저장소 폴더 안에 `dataset_v2/` 폴더를 만듭니다.
   (`dataset_v2/train`, `dataset_v2/valid` 구조가 되어야 합니다. `data.yaml`이 이 경로를 가리킵니다.)
2. 학습 실행:
   ```bash
   python3 -c "from ultralytics import YOLO; YOLO('yolo26n.pt').train(data='data.yaml', epochs=30, imgsz=640, device='cpu')"
   ```
3. 학습이 끝나면 새 모델이 `runs/detect/train.../weights/best.pt`에 생깁니다. 이걸 폴더의 `best.pt`에 덮어쓰면 반영됩니다.

> Apple Silicon(M1~M3) 맥에서는 `device='mps'`가 오히려 매우 느릴 수 있어 `device='cpu'`를 권장합니다.

---

## 데이터 출처

학습 데이터: Roboflow **skin-allergy** 공개 데이터셋 (라이선스: CC BY 4.0)
https://universe.roboflow.com/skin-allergy/skin-allergy-wdez5

---

## 발표 자료 (`presentation/`)

| 파일 | 내용 |
|---|---|
| `ANCHOR_A팀_피부병변진단AI_발표.pptx` | 우송대 앵커 경진대회 발표 슬라이드 (9장, 5분 발표용) |
| `발표스크립트_예상질문.hwp` | 슬라이드별 발표 스크립트 + 예상 질문과 답변 (한글) |
| `발표스크립트_예상질문.hwpx` | 위 문서의 HWPX 버전 (.hwp가 안 열릴 때 사용) |
