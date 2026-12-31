<!-- README | handgonpo/subject10_pose_action -->
<div align="center">

<img src="./docs/pose-action/hero.png" width="100%" alt="Pose & Action Recognition — 실시간 자세 추정과 동작 인식, 비솔 AI 캠퍼스 교과 10" />

# Real-time Pose & Action Recognition
### YOLO Pose · Skeleton Sequence · Random Forest · VAE

**영상 속 사람의 자세를 관절 좌표로 변환하고, 시간에 따른 움직임을 분석하여 동작을 분류하는 산업안전 응용 Vision AI 교육 프로젝트입니다.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLO Pose](https://img.shields.io/badge/YOLO-Pose-624BC0?style=for-the-badge&logo=ultralytics&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

[프로젝트 소개](#overview) · [파이프라인](#pipeline) · [동작 클래스](#actions) · [모델 평가](#evaluation) · [수업 구성](#curriculum) · [실행 안내](#getting-started)

</div>

---

<a id="overview"></a>
## Project Overview | 프로젝트 소개

**비솔 AI 캠퍼스 · 현장 데이터 기반 Vision AI & Vertical AI 융합 전문가 양성 · 교과 10**

단일 이미지의 정적인 자세 추정을 넘어, 동작의 시작부터 종료까지 시간적 변화를 분석하는 실습을 설계했습니다. 데이터 수집, 품질 검증, 모델 학습, 실시간 추론, 성능 분석을 연결하여 향후 산업안전·관제 시스템에 적용할 수 있는 핵심 기술을 학습합니다.

| 핵심 기능 | 구현 및 학습 내용 |
| :--- | :--- |
| **Pose Estimation** | YOLO Pose 기반 2D Keypoint 추출, Skeleton 시각화 및 품질 확인 |
| **Feature Engineering** | 관절 각도 계산, 위치·크기 정규화, 좌우 반전, 프레임 및 시계열 특징 구성 |
| **Data Quality** | Keypoint QA, 수동 검토, 승인 데이터 구성, 피험자 단위 분할 및 데이터 누수 검증 |
| **Action Recognition** | Random Forest 기반 6개 동작 클래스 분류, 정적 특징과 시계열 특징 비교 |
| **Real-time Inference** | MP4/IP Webcam 입력, 슬라이딩 윈도우, 신뢰도 임계값 및 안정화 |
| **Multi-person Tracking** | 다중 인원 추적·동작 분석 및 추적 로그 비교 |
| **Model Improvement** | 학습 데이터 증강, Jitter 강도 비교, 정상 동작 기반 VAE 이상 패턴 실험 |
| **Reproducibility** | 분류 평가, 오분류 분석, 실시간 A/B 비교, 웹 결과 생성 및 재현성 검증 |

---

<a id="pipeline"></a>
## System Pipeline | 전체 처리 구조

<img src="./docs/pose-action/pipeline.png" width="100%" alt="학습 과정과 실시간 추론 흐름: 데이터 수집 → Keypoint QA → 시계열 특징 → RF 모델 학습 및 평가; MP4/IP Webcam → Pose → 윈도우 → 동작 분류 → 결과" />

### 실시간 동작 분석 기본 설정

실제 [day07_realtime.json](./configs/day07_realtime.json)의 설정값을 기준으로 정리했습니다. 프로젝트 조건에 따라 조정할 수 있습니다.

| 항목 | 기본값 | 목적 |
| :--- | :---: | :--- |
| Window | 5초 | 시간에 따른 동작 변화 분석 |
| 최소 윈도우 충족률 | 80% | 충분한 관측 구간 확보 |
| 최소 유효 특징 비율 | 60% | 관절 추출 품질 기준 |
| 추론 간격 | 0.25초 | 주기적으로 동작 분류 수행 |
| 신뢰도 임계값 | 0.55 | 낮은 신뢰도의 예측 구분 |
| 안정화 버퍼 | 5회 / 최소 3표 | 프레임 사이의 결과 변동 완화 |

> 자세 추정은 관절 좌표를 찾는 단계이며, 동작 분류는 일정 시간 동안 관절이 어떻게 변하는지를 분석하는 별도의 단계입니다. VAE는 정상 패턴 기반 이상 점수 실험에 사용하며 Random Forest 분류 결과와 구분합니다.

---

<a id="actions"></a>
## Action Classes | 동작 분류 대상

<img src="./docs/pose-action/action-classes.png" width="100%" alt="6개 동작: 허리 굽혔다 펴기, 다리 들었다 내리기, 걷기 방향 전환, 음료 마시기, 앉았다 일어서기, 손 흔들기" />

실제 [action_classes.csv](./configs/action_classes.csv)에 정의된 6개 동적 동작입니다. 이 동작들은 자세·동작 분석의 학습 대상이며, 위험·정상 여부를 직접 정의한 산업안전 판정 클래스는 아닙니다.

---

<a id="evaluation"></a>
## Baseline Evaluation | 모델 평가

<img src="./docs/pose-action/evaluation.png" width="100%" alt="Day 06 평가: Validation 표본 6개, 정확도 66.7%, Macro F1 55.6%; Test 표본 6개, 정확도와 Macro F1 100%; 소규모 표본으로 현장 성능을 보장하지 않음" />

| 평가 데이터 | Accuracy | Macro F1 | 표본 수 |
| :--- | ---: | ---: | ---: |
| [Validation](./reports/day06/metrics/validation_metrics.txt) | 66.7% | 55.6% | 6 |
| [Test](./reports/day06/metrics/test_metrics.txt) | 100.0% | 100.0% | 6 |

**평가 및 개선 방향**

- 피험자 단위 학습·검증·테스트 분리로 동일 인물 데이터가 섞이는 누수 문제를 점검합니다.
- 검증 결과에서는 drink_return, walk_turn_walk의 recall이 0.00입니다. 오분류 원인을 분석하고 데이터 다양성 및 특징 구성을 개선할 필요가 있습니다.
- Test 6건 모두 정분류되었으나 클래스별 표본이 1건에 불과합니다. 두 평가 세트 모두 소규모이며 산업 현장의 일반화 성능이나 상용 안전 시스템 정확도를 의미하지 않습니다.
- [Day 06 전체 평가 결과](./reports/day06) · [Day 07 실시간 분석](./reports/day07) · [Day 08 다중 인원 추적](./reports/day08) · [Day 09 증강·VAE 실험](./reports/day09) · [Day 10 최종 검증](./reports/day10)

---

<a id="curriculum"></a>
## Curriculum | 10일차 교육 운영

영상 처리 기초에서 모델 개선 및 결과 재현까지 점진적으로 난이도를 높이는 실습 과정입니다.

| 일차 | 주요 교육 내용 | 대표 실습 코드 |
| :---: | :--- | :--- |
| Day 01 | 개발환경과 이미지·영상 입력 | [환경 확인](./scripts/00_check_environment.py) · [영상 입력](./scripts/02_video_input.py) |
| Day 02 | YOLO Pose와 자세 추출 품질 확인 | [자세 상세 분석](./scripts/07_pose_image_detail.py) · [Skeleton 품질](./scripts/08_draw_skeleton_quality.py) |
| Day 03 | 관절 각도·정규화·프레임 특징 | [관절각](./scripts/12_joint_angle.py) · [정규화](./scripts/13_normalize_pose.py) · [특징 생성](./scripts/16_make_frame_feature.py) |
| Day 04 | 클립·키프레임·동작 시퀀스 구축 | [시퀀스 생성](./scripts/22_build_action_sequences.py) · [단계 검사](./scripts/24_inspect_sequence_stages.py) |
| Day 05 | 데이터 QA·검토·피험자별 데이터 분할 | [Keypoint QA](./scripts/27_keypoint_qa.py) · [피험자 분할](./scripts/30_build_subject_split.py) · [누수 검사](./scripts/31_check_split_leakage.py) |
| Day 06 | Random Forest 학습·비교·평가 | [RF 학습](./scripts/35_train_rf_baseline.py) · [Validation](./scripts/36_evaluate_validation.py) · [Test](./scripts/40_evaluate_test.py) |
| Day 07 | 영상·IP Webcam 실시간 추론 | [영상 실시간 분석](./scripts/42_realtime_action_video.py) · [IP Webcam](./scripts/44_ip_webcam_action_realtime.py) |
| Day 08 | 사람 추적 및 다중 인원 동작 분석 | [영상 추적](./scripts/47_track_sbu_video.py) · [다중 인원](./scripts/49_ip_webcam_multi_person_action.py) |
| Day 09 | 증강·Jitter·VAE 이상 패턴 실험 | [증강 학습](./scripts/54_train_augmented_rf.py) · [VAE 학습](./scripts/58_train_normal_vae.py) · [VAE 임계값 비교](./scripts/61_compare_vae_thresholds.py) |
| Day 10 | 실패 분석·A/B 비교·웹 결과·재현성 | [실패 사례](./scripts/65_build_failure_catalog.py) · [웹 결과 생성](./scripts/67_build_web_result.py) · [재현성 검증](./scripts/69_verify_reproducibility.py) |

---

## Repository Structure | 프로젝트 구조

```text
subject10_pose_action/
├── configs/           # 동작 라벨, 분할·모델·추론·증강 설정
├── scripts/           # 일차별 학습·분석·평가·검증 실행 스크립트
├── src/               # 공통 기능 구현
├── reports/           # Day 01~10 분석 및 평가 산출물
├── web/day10/         # 최종 결과 확인용 웹 자료
├── docs/pose-action/  # README 설명 이미지
├── pyproject.toml     # Python 의존성 및 개발 환경
└── uv.lock            # 의존성 잠금 파일
```

[configs](./configs) · [scripts](./scripts) · [src](./src) · [reports](./reports) · [web/day10](./web/day10) · [pyproject.toml](./pyproject.toml)

---

<a id="getting-started"></a>
## Getting Started | 실행 안내

Python 3.11 이상 및 uv 기반 의존성 관리 환경이 필요합니다. 저장소 루트에서 실행합니다.

```bash
git clone https://github.com/handgonpo/subject10_pose_action.git
cd subject10_pose_action

uv sync
uv run python scripts/00_check_environment.py
```

다음 단계는 [scripts](./scripts)의 일차별 파일과 [configs/project.json](./configs/project.json)을 확인하여 진행합니다.

- 데이터 파일, 영상 입력 경로, YOLO 가중치, 학습된 분류 모델 등 각 실습의 선행 산출물이 준비되어 있어야 합니다.
- Day 01–05의 데이터·특징·분할 과정을 선행한 뒤 Day 06 모델을 학습하고, Day 07 이후 실시간 및 다중 인원 분석을 진행합니다.
- GPU/CUDA 사용 여부와 IP Webcam 경로는 개인 실습 환경에 맞춰 확인합니다. 실제 환경에서 명령을 새로 실행해 검증한 것은 아니므로 추가 설정이 필요할 수 있습니다.

---

## Tech Stack

| 분야 | 기술 |
| :--- | :--- |
| Pose & Vision | Ultralytics YOLO Pose, OpenCV |
| Data & Feature | NumPy, Pandas, 관절 좌표, 정규화, 시계열 특징 |
| Machine Learning | Random Forest, Scikit-learn, Joblib |
| Deep Learning | PyTorch, VAE |
| Analysis & Reporting | Matplotlib, CSV, JSON, 평가·추론 로그 |
| Web & API 환경 | FastAPI, Uvicorn, HTML, python-multipart |
| Development | Python 3.11+, uv, Pytest, Ruff, Git/GitHub |

---

## Industrial AI Extension | 산업안전 응용 확장

본 저장소는 자세 추정과 시계열 동작 분석 중심의 핵심 Vision AI 실습 프로젝트입니다. 이후 교육 프로젝트에서는 다음 영역과 연결합니다.

- **산업안전 AI:** 작업자 자세·동작 분석, 기준 동작과의 비교, 위험 후보 탐지
- **AI 서비스 통합:** FastAPI/DRF, 데이터베이스, 실시간 결과 UI와 연동
- **Edge–Cloud 설계:** Jetson·카메라 입력, GPU 추론, 모니터링 및 저장·분석 설계
- **XR/디지털 트윈:** 모션캡처 기준 동작·Three.js 또는 Unreal 시각화와 비교 설계

위 내용은 후속 프로젝트의 확장 방향이며, 해당 기능이 모두 이 저장소에 구현·배포되었다는 의미는 아닙니다. 실제 산업 안전 판정은 현장 검증 및 별도의 안전 절차가 필요합니다.

## Related Projects | 연계 교육·개발 저장소

| 프로젝트 | 저장소 |
| :--- | :--- |
| Vision AI 전체 교육과정 | [Vision_AI_Class](https://github.com/handgonpo/Vision_AI_Class) |
| YOLO11n 객체검출 실습 | [subject8_yolo11n_demo](https://github.com/handgonpo/subject8_yolo11n_demo) |
| OpenCV 머신비전 | [subject9_openCV](https://github.com/handgonpo/subject9_openCV) |
| AI 통합 플랫폼 | [subject13_ai_platform](https://github.com/handgonpo/subject13_ai_platform) |
| AI 서비스 운영·모니터링 실습 | [ai_monitoring_lab](https://github.com/handgonpo/ai_monitoring_lab) |

---

<div align="center">

**AI Education · Vision AI · Industrial AI · R&D**

[Youjung Lee / handgonpo](https://github.com/handgonpo) · [전체 공개 프로젝트](https://github.com/handgonpo?tab=repositories)

<sub>비솔 AI 캠퍼스 교육용 프로젝트 | 실제 학습·검증 결과와 개념 설명 이미지를 구분하여 제시합니다.</sub>

</div>
