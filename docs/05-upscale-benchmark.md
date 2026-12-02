# Phase 4 — 원본 이미지 해상도 보강 (업스케일 비교)

측정일: 2026-12-01 · 회사 PC (RTX 3050 8GB, 측정 당시 다른 앱이 VRAM 약 3.7~3.9GB 사용 중) · 원본은 읽기만 함(해시 불변)
원자료: `workspace/<캐릭터>/upscale/results.json`, 결과 이미지 `workspace/<캐릭터>/upscale/*.png`, 비교 이미지 `workspace/<캐릭터>/upscale/compare/*.png`

## 1. 후보와 선정 이유

| 후보 | 방식 | 라이선스 | 비고 |
|---|---|---|---|
| Bicubic / Lanczos | 일반 보간 (PIL) | – | 기준선 |
| Real-ESRGAN `RealESRGAN_x4plus_anime_6B` (17.9MB) | AI, 4배 고정 | BSD-3 | 애니 전용 |
| Real-ESRGAN `RealESRGAN_x4plus` (67MB) | AI, 4배 | BSD-3 | 일반(사진) 계열 |
| Real-ESRGAN `realesr-animevideov3` (2.5MB) | AI, 4배 | BSD-3 | 애니 동영상용, 초경량 |
| **Real-CUGAN** (bilibili, 각 5MB) | AI, **2·3·4배 직접 출력** | MIT | 애니 전용, conservative / no-denoise |
| (제외) APISR | – | GPL-3.0 + "학술용" | 라이선스 |
| (제외) 4x-AnimeSharp 등 | – | CC-BY-NC | 비상업 |

- 로더: **spandrel 0.4.2** (MIT). Real-ESRGAN 공식 패키지의 `basicsr`가 최신 torchvision과 맞지 않아 쓰지 않음. 모든 모델이 Windows + Python 3.13에서 그대로 로드됨.
- 4배 전용 모델의 2배·3배 결과는 **모델 4배 출력을 Lanczos로 축소**한 것입니다(`results.json`의 `post_resize`에 기록. 파일명은 `__x2__`). Real-CUGAN 2·3·4배는 모델이 직접 출력합니다.
- 타일 처리: 384px 타일, 32px 겹침, 선형 가중 블렌딩. 단위 테스트에서 통째 처리와 차이가 1 이하로 타일 경계 없음을 확인했습니다(`backend/tests/test_upscale.py`). 결과 이미지에서도 타일 경계는 보이지 않았습니다.

## 2. 투명도(알파) 처리

원본 투명 영역의 RGB는 모두 (0,0,0)이고, 캐릭터 내부 알파는 252~253입니다.

| 항목 | 방식 | 결과 |
|---|---|---|
| 투명 영역 RGB | **naive**: 그대로(검정) 확대 | 외곽에 회색·검은 테두리. 백설 흰 머리에서 흰 배경일 때 뚜렷함 |
| | **bleed**: 가장 가까운 불투명 색을 투명 영역으로 번진 뒤 확대 | 원본의 분홍빛 외곽선 유지 (**채택**) |
| 알파 확대 | **Lanczos** (별도 채널) | 부드러움, 원본 일치도 높음 (alpha MAE 0.11~0.13) (**채택**) |
| | **AI 모델로 알파도 확대** (anime6B) | 외곽이 날카롭지만 어두운 테두리가 생김: 외곽 밝기 변화 흑설 −15.7, 백설 −27.9, alpha MAE 1.0~1.2 |
| 내부 알파 252~253 | 기본: **그대로 보존** | 모든 결과 파일 |
| | `__opaquefix` 변형: α≥250 → 255 | 별도 파일로만 저장. 자동 적용하지 않음 |

비교 이미지: `upscale/compare/<캐릭터>__edge_auto__alpha.png` (반투명 경계가 가장 많은 영역을 자동으로 골라 흰·검정 배경에 합성)

## 3. 성능 (실측, bleed + Lanczos 알파 기준)

| 방식 | 배율 | 장치 | 처리 시간 | GPU 최대 할당 | RAM 최대 | 출력 크기 (흑설) |
|---|---|---|---|---|---|---|
| Lanczos | 2 / 3 / 4 | CPU | 0.28 / 0.49 / 0.76 s | – | 1.2GB | 2.9 / 5.2 / 7.8 MB |
| Real-CUGAN conservative | 2 / 3 / 4 | GPU | 1.6 / 3.0 / 2.9 s | 518 / 1155 / 599 MiB | 1.6~2.5GB | 2.8 / 5.4 / 8.4 MB |
| Real-CUGAN conservative | 3 | **CPU** | **26.1 s** | – | 3.1GB | 5.3 MB |
| Real-ESRGAN anime6B | 4 | GPU / **CPU** | 5.8 s / **59.9 s** | 1162 MiB | 2.2~2.9GB | 9.4 MB |
| Real-ESRGAN animevideov3 | 4 | GPU / **CPU** | 2.0 s / **6.4 s** | 74 MiB | 1.4~2.1GB | 13.7 MB |
| Real-ESRGAN x4plus | 4 | GPU | 14.4 s | 1185 MiB | 2.2GB | 11.5 MB |

모델 로드는 0.02~0.1초입니다(작은 가중치). 8GB GPU에서 메모리 부족은 없었고, 384px 타일 기준 최대 1.2GB입니다. 모든 모델이 **CPU에서도 실행**됩니다.

### 원본 일치도 (결과를 원본 크기로 줄여 원본과 비교, 보이는 픽셀 기준 RGB PSNR)

| | Lanczos x4 | CUGAN cons. x4 | CUGAN no-den. x4 | animevideov3 x4 | anime6B x4 | x4plus x4 |
|---|---|---|---|---|---|---|
| 흑설 | 43.3 dB | 37.5 | 35.4 | 36.4 | 33.2 | 35.4 |
| 백설 | 43.8 dB | 36.4 | 34.4 | 32.5 | 31.1 | 34.0 |

선명하게 만드는 AI일수록 값이 낮게 나오므로 이 수치만으로 화질을 판단하지 않습니다. **명암과 선이 원본에서 얼마나 벗어났는지**를 보는 보조 지표로만 씁니다.

## 4. 육안 비교 (같은 표시 배율: 원본 1px = 화면 4~6px)

비교 이미지: `upscale/compare/hukseol__{eyes,face,hair_thin,ribbon_metal,frill,hand}__x4_models.png`, `__A.png`(Lanczos/anime6B/CUGAN), `__B.png`(x4plus/animevideov3/CUGAN no-denoise), `<캐릭터>__eyes__cugan_scales.png`(CUGAN 2·3·4배)

| 후보 | 관찰 | 디자인 변형 |
|---|---|---|
| Lanczos | 원본에 가장 충실하지만 흐림 | 없음 |
| **Real-CUGAN conservative** | 선명함, **원본 명암과 선 굵기 유지**, 하이라이트와 속눈썹 보존 | 거의 없음 (홍채 안 미세 무늬가 약간 매끈해짐) |
| Real-CUGAN no-denoise | 선명하지만 원본의 압축 노이즈까지 강조 | 노이즈 강조 |
| Real-ESRGAN anime6B | 가장 선명. 외곽선을 굵고 진하게 만들고 피부 명암을 평평하게 함 | **있음**: 그림체가 셀 채색 쪽으로 바뀜 |
| Real-ESRGAN animevideov3 | 선명, 빠름, 약간 거친 질감 | 약간 |
| Real-ESRGAN x4plus | 피부가 플라스틱처럼 뭉개짐, 눈 하이라이트 변형 | **있음** (사진용 모델) |

**원본에 없던 장식이나 패턴이 새로 추가된 사례는 보지 못했습니다.** 변형은 선 굵기와 명암 평탄화 수준입니다.

## 5. 결론

- **가장 적절한 업스케일 모델: Real-CUGAN conservative** (MIT, 5MB, 2·3·4배 직접 출력, GPU 약 3초 / CPU 약 26초)
- 처리 방식: RGB는 bleed 후 모델로 확대, 알파는 Lanczos로 별도 확대, 내부 알파는 그대로 보존
- **작업 해상도: 3배 (3147×4500)**
  - 같은 표시 배율에서 2·3·4배 사이에 화질 차이가 거의 없음 (업스케일은 정보를 만들지 않음)
  - 4500px 높이는 전신 Live2D 캔버스로 흔히 쓰는 범위이고, 얼굴 폭이 약 500px라 복원 모델 입력 해상도(512~1024)와도 맞음
  - 4배(4196×6000)는 파일과 작업 비용만 늘고 얻는 것이 없음
- 업스케일은 **원본에 없던 디테일을 만들지 않습니다.** 눈, 입, 눈썹 같은 작은 파츠의 실제 정보량은 늘지 않으며 경계가 매끈해질 뿐입니다.

### 결과 파일 이름 규칙
`<캐릭터>__<방식>__x<배율>__<bleed|naive>__alpha-<lanczos|bicubic|model>[__opaquefix].png`
예: `hukseol__realcugan-x3-conservative__x3__bleed__alpha-lanczos.png` = Real-CUGAN 3배, bleed 전처리, Lanczos 알파, 원본 알파 보존
