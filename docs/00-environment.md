# Phase 0 — 실행 환경 검증

측정일: 2026-12-01 · 대상: 회사 PC · 원본 측정값: [00-environment.result.json](00-environment.result.json)

## 1. 시스템 (읽기 전용 조사)

| 항목 | 결과 |
|---|---|
| OS | Windows 11 Pro 10.0.26300 |
| PowerShell | 7.6.10 기본 셸, Windows PowerShell 5.1도 있음 (실행 스크립트는 5.1에서 검증함) |
| CPU | Intel Core i7-13700K, 16코어 / 24스레드 |
| RAM | 31.8 GB (조사 시점 여유 **1.4 GB**: Chrome, Docker, Slack 등 실행 중) |
| GPU | NVIDIA GeForce RTX 3050, 8192 MiB, Compute Capability 8.6 |
| NVIDIA 드라이버 | 610.88 (nvidia-smi 표시 CUDA UMD 13.3) |
| CUDA Toolkit (nvcc) | **설치 안 됨**. 필요 없음 (PyTorch wheel에 CUDA 런타임이 들어 있음) |
| 조사 시점 VRAM 사용량 | 3542 MiB / 8192 MiB (데스크톱 앱이 사용 중) |
| Python | 3.13.1 (시스템 전역, `%LOCALAPPDATA%\Programs\Python\Python313`), pip 24.3.1 |
| Node.js / npm | 22.14.0 / 11.1.0 (nvm4w) |
| Git | 2.42.0.windows.2 |
| 디스크 | C: 여유 15.6 GB → 설치 후 15.1 GB · D: 여유 40.5 GB → 35.6 GB |

> nvidia-smi의 "CUDA 13.3"은 **드라이버가 지원하는 최대 CUDA 버전**이며, CUDA Toolkit 설치 여부와는 관계가 없습니다.

## 2. 프로젝트 전용 환경 (시스템 환경은 변경하지 않음)

- C: 여유 공간이 부족해서 사용자와 합의한 대로 **가상환경과 모델은 D:에 둠**
  - venv: `D:\live2d-parts-studio-env\.venv` (시스템 Python 3.13.1 기반, 시스템 site-packages는 건드리지 않음)
  - 모델: `D:\live2d-parts-studio-env\models`
  - 경로는 git에서 제외된 `local.json`으로만 지정함. 다른 PC에서는 `local.example.json`을 복사해 수정하면 됨 (코드에 절대 경로 없음)
- pip는 `--no-cache-dir`로 실행해 C: 캐시가 쌓이지 않게 함
- 관리자 권한 설치, 드라이버 변경, 시스템 PATH 변경은 하지 않음

### PyTorch 선택

| 후보 인덱스 | 최신 | 선택 |
|---|---|---|
| cu126 | 2.14.1 | |
| cu128 | 2.11.0 (지원 종료) | |
| **cu130** | **2.14.1** | ✅ 드라이버 610.88이 CUDA 13.x를 지원함. 최신 2.15보다 한 단계 보수적인 선택 |
| cu132 | 2.15.0 | |

설치: `pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130`
→ `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`. 전체 고정 버전은 [backend/requirements/lock-win-cu130.txt](../backend/requirements/lock-win-cu130.txt)에 있음

## 3. 실행 검증 결과

| 검증 항목 | 결과 | 값 |
|---|---|---|
| torch import | ✅ 성공 | 4.25 s (콜드 스타트) |
| `torch.cuda.is_available()` | ✅ 성공 | True |
| GPU 장치 이름 | ✅ 성공 | NVIDIA GeForce RTX 3050 (8191 MiB, CC 8.6) |
| GPU Tensor 연산 | ✅ 성공 | 4096² matmul ×10 = 0.39 s (첫 실행 워밍업 포함) |
| CPU Tensor 연산 | ✅ 성공 | 2048² matmul ×5 = 0.11 s (16 스레드) |
| GPU/CPU 결과 일치 | ✅ 성공 | 최대 절대오차 4.6e-5 (float32) |
| GPU 메모리 확인 | ✅ 성공 | 시작 시 여유 7201 MiB, 최대 할당 200 MiB, 해제 후 여유 7169 MiB |
| CPU fallback | ✅ 성공 | `CUDA_VISIBLE_DEVICES=-1`일 때 `auto→cpu`, `cuda→cpu` + 경고 출력 |

장치 선택 로직: [backend/app/utils/device.py](../backend/app/utils/device.py). `auto | cuda | cpu`를 지원하고, CUDA를 쓸 수 없으면 CPU로 전환함.

## 4. 분할 모델 설치 및 동작 확인 (도형 smoke test)

| 모델 | 출처 / 라이선스 | 체크포인트 | GPU | CPU |
|---|---|---|---|---|
| SAM 2.1 Tiny | facebookresearch/sam2, Apache-2.0 | 148.8 MB, sha256 `7402e0d8…` | ✅ IoU 0.995 | ✅ IoU 0.995 |
| SAM 2.1 Small | facebookresearch/sam2, Apache-2.0 | 175.9 MB, sha256 `6d1aa6f3…` | ✅ IoU 0.996 | ✅ IoU 0.996 |
| MobileSAM | ChaoningZhang/MobileSAM, Apache-2.0 | 38.8 MB, sha256 `6dbb9052…` | ✅ IoU 0.994 | ✅ IoU 0.994 |
| See-through 파서 (SAM-HQ ViT-H, 19클래스) | shitagaki-lab/see-through (코드) + HF `24yearsold/l2d_sam_iter2` (가중치), 둘 다 Apache-2.0 | 1234.8 MB | ✅ 로드 11.1 s, 추론 0.64 s, VRAM 최대 2360 MiB | ✅ 로드 4.8 s, 추론 11.5 s, RAM 약 3.0 GB |

- SAM2는 nvcc가 없으므로 `SAM2_BUILD_CUDA=0`으로 설치함. 선택 사항인 CUDA 후처리 확장(구멍 채우기)만 빠지고 추론에는 영향이 없음
- 위 IoU는 **합성 도형 기준이며 일러스트 품질과는 관계없음**. 일러스트 품질은 Phase 1에서 평가함

## 5. 집 PC (내장 그래픽) 이전 방법

1. 저장소를 복제한 뒤 `local.example.json`을 `local.json`으로 복사하고 경로를 수정
2. `python -m venv backend\.venv` → CPU wheel 설치: `pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cpu`
3. `set SAM2_BUILD_CUDA=0` 후 `pip install --no-build-isolation -r backend\requirements\base.txt`
4. 모델 파일을 `models/`(또는 `local.json`의 `models_dir`)에 복사
5. `workspace/` 폴더를 통째로 복사하면 결과를 이어서 사용 가능. 메타데이터의 모든 경로는 프로젝트 기준 상대 경로임
6. `.\scripts\l2d.ps1 env`로 확인 → `auto`가 cpu로 선택되는지 확인

**집 PC는 실제로 검증하지 않았음 (미검증).** 위 CPU 수치는 i7-13700K 기준이라 집 PC에서는 더 느릴 수 있음.
