# Live2D Parts Studio — 추가 기술 검증 보고서 (Phase 4~5)

작성일: 2026-12-01 · 대상: 흑설, 백설 · 회사 PC (RTX 3050 8GB, i7-13700K)
세부 문서: [05 업스케일](05-upscale-benchmark.md) · [06 확대 재분리](06-upscaled-segmentation.md) · [07 복원](07-part-restoration.md) · [08 눈·입](08-eye-mouth-feasibility.md) · 이전 단계: [04 PoC 보고서](04-poc-report.md)

## 요약

- **해상도 보강**: 성공. Real-CUGAN conservative 3배(3147×4500)를 선정했고, 디자인 변형은 거의 없습니다. 다만 업스케일이 원본에 없는 디테일을 만들지는 않습니다.
- **확대 원화 재분리**: 정확도 개선은 없습니다. 원본 마스크를 부드럽게 확대하고 눈·얼굴만 다시 생성하는 혼합 방식이 가장 효율적입니다.
- **가려진 영역 복원**:
  - 얼굴 피부, 이마, 뒷머리, 단색 의상처럼 넓고 단순한 영역은 **부분 성공**입니다. 앞·옆머리와 머리 전체를 움직였을 때의 빈 공간은 거의 없어집니다.
  - 팔, 다리, 치마, 프릴처럼 형태가 있는 구조는 **실패**했습니다.
  - 생성형 SD1.5는 캐릭터를 바꿔서 **실패**했습니다.
  - Live2D 특화 모델(See-through 레이어 분해)은 이 PC에서 **실행하지 못했습니다(미검증)**.
- **눈·입**: 눈 흰자·홍채·동공·속눈썹 초안은 **부분 성공**입니다. 감은 눈과 입 벌림은 원본에 없어서 **불가**합니다.
- **판단**: 그림을 그리지 않는 사용자가 "AI + Photoshop"만으로 방송용 전신 Live2D 원화를 완성하기는 **아직 어렵습니다.** 다만 파츠 분리와 단순 영역 복원 초안은 작업량을 확실히 줄여 줍니다. 정식 프로그램은 **범위를 좁혀 조건부로 추천**합니다.

## 필수 항목

| 항목 | 상태 | 결과 |
|---|---|---|
| 가장 적절한 업스케일 모델 | **성공** | Real-CUGAN conservative (MIT, 5MB, 2·3·4배 직접 출력). Real-ESRGAN anime6B는 더 선명하지만 선 굵기와 명암을 바꿈 |
| 가장 적절한 작업 해상도 | **성공** | 3배 3147×4500. 4배는 이득 없이 비용만 늘어남 |
| 원본 디자인 변형 여부 | **성공 (변형 거의 없음)** | CUGAN: 새 장식이나 패턴 없음, 홍채 미세 무늬가 약간 매끈해짐. 알파는 Lanczos로 별도 확대해 내부 252~253 유지. `__opaquefix`는 별도 파일 |
| 확대 원화의 파츠 분리 개선 | **실패 (개선 없음)** | 눈·얼굴 경계만 매끈해지고 백설 손·입은 나빠짐. SAM과 파서는 내부 1024px 처리라 정보량이 같음 |
| 복원 성공 사례 | 부분 성공 | 얼굴 이마·눈·입 자리 피부(push-pull), 앞·옆머리 이동 시 빈 공간 0, 머리 전체 이동 시 빈 공간 흑설 14,039 → 901px, 뒷머리 질감(LaMa 애니), 가슴 리본 아래 상의 |
| 복원 실패 사례 | 실패 | 소매 아래 팔(소매 색으로 채워짐), 치마 아래 다리(범위 계산 오류), 허리 리본 아래 치마(흑설: 레이어 순서 때문에 정면 손상 / 백설: 범위 오류), SD1.5(새 눈과 머리를 그림), See-through(메모리 부족) |
| 얼굴 복원 품질 | **부분 성공** | 정면 보존은 원본과 최대 3/255 차이. 피부 그라데이션은 자연스럽지만 이마 위쪽에 앞머리 선 조각이 남고, 눈꺼풀 음영이 없음 |
| 머리카락 복원 품질 | **부분 성공** | 뒷머리 질감은 흉내내지만 실루엣(정수리 모양)은 추정이라 수작업 필요 |
| 의상 복원 품질 | 부분 성공 ~ 실패 | 단색 시스루 상의는 가능. 주름 치마, 프릴, 소매 안쪽은 실패 |
| 눈·입 세부 파츠 | **부분 성공 / 불가** | 흰자·홍채·동공·위 속눈썹은 규칙 기반으로 분리 가능. 시선용 홍채·흰자 보완은 평평한 생성. 감은 눈, 입 내부, 치아, 혀는 원본에 없어 새로 그려야 함 |
| GPU / CPU 성능 | **성공** | 업스케일 3배: GPU 3s / CPU 26s. LaMa: GPU 0.1~1.1s. push-pull: CPU 0.05s. SD1.5: GPU 5~23s(VRAM 2.6~3.7GB). 8GB에서 메모리 부족 없음(See-through 제외) |
| Photoshop / Cubism 실제 호환성 | **미검증** | 독립 라이브러리(psd-tools)로 재검증만 함 |

## Photoshop 수동 작업이 필요한 부분

1. 생성 영역 검토(PSD `_Generated_Area` 그룹, 노란색)와 수정
2. 이마 위쪽에 남은 앞머리 선 조각 지우기, 눈꺼풀 음영
3. 뒷머리 정수리 실루엣과 가닥 방향
4. 팔(소매 안쪽), 다리(치마 안쪽), 치마 본체, 프릴 사이: **직접 그려야 함**
5. 눈썹(가려짐), 감은 눈, 입 모양(립싱크), 치아와 혀: **새로 그려야 함**
6. 앞머리, 옆머리, 뒷머리 경계(Phase 3에서 이어지는 C 등급 항목)

## 생성된 결과물

| 종류 | 경로 |
|---|---|
| 업스케일 결과 (전 후보) | `workspace/<캐릭터>/upscale/<캐릭터>__<방식>__x<배율>__...png` |
| 업스케일 비교 (같은 배율) | `workspace/<캐릭터>/upscale/compare/` (`*__x4_models.png`, `*__A.png`, `*__B.png`, `*__eyes__cugan_scales.png`, `*__edge_auto__alpha.png`) |
| 선정 작업본 원화 (3배) | `workspace/<캐릭터>_up3x_sel/original/001.png` (+ `SOURCE.json`) |
| 작업본 파츠 / 마스크 | `workspace/<캐릭터>_up3x_sel/parts/`, `masks/` |
| 확대 재분리 방식 비교 | `workspace/<캐릭터>_up<2|3>x/previews/approach_*.png` |
| 복원 결과 (작업·방식별) | `workspace/<캐릭터>_up3x_sel/restoration/<작업>/<방식>/` |
| 선정된 복원 | `workspace/<캐릭터>_up3x_sel/restoration/selected.json` |
| 복원 비교 | `workspace/<캐릭터>_up3x_sel/previews/restore_face_compare.png`, `restore_<작업>.png` |
| 이동 전후 비교 | `workspace/<캐릭터>_up3x_sel/previews/move_<동작>.png`, `move_summary.json` |
| 눈 세부 분리 | `workspace/<캐릭터>_up3x_sel/eyesplit/`, `previews/eye_split.png` |

**사용자 확인용 추천 순서**:
1. `upscale/compare/<캐릭터>__face__x4_models.png` (원본과 확대 비교)
2. `<캐릭터>_up3x_sel/previews/restore_face_compare.png` (얼굴 복원 전후)
3. `move_head_shift.png`, `move_bangs_up.png` (움직임 전후)
4. 뷰어

## PSD

| PSD | 경로 |
|---|---|
| 원본 해상도 (Phase 3, 보존) | `workspace/<캐릭터>/exports/<캐릭터>_photoshop.psd`, `_cubism.psd` |
| 확대 원화, 복원 전 | `workspace/<캐릭터>_up3x_sel/exports/<캐릭터>_up3x_sel_photoshop.psd`, `_cubism.psd` |
| 확대 원화, **복원 후 (검증용)** | `workspace/<캐릭터>_up3x_sel/exports/<캐릭터>_up3x_sel_restored_photoshop.psd`, `_restored_cubism.psd` |

- 복원 후 Photoshop용 PSD
  - 복원 레이어 이름 끝에 `__RESTORED_unreviewed`
  - `_Generated_Area`(숨김)와 `_Original_Parts_Review`(숨김) 그룹으로 원본과 복원을 비교할 수 있음
- 모든 PSD는 psd-tools로 다시 읽어 캔버스, 레이어 이름·순서·위치, 픽셀과 알파를 검증했습니다. Cubism용은 정적 점검을 통과했습니다.
- **Photoshop과 Cubism에서 실제로 열어 보는 확인은 미검증입니다.**

## 뷰어 실행

```powershell
.\scripts\l2d.ps1 viewer      # → http://127.0.0.1:8765/  (localhost 전용)
```
- 위쪽 목록에서 **"흑설 · 3배 확대 (선정 작업본)"** 등을 고릅니다. 이름만으로 원본과 확대본을 구분할 수 있습니다.
- **복원본 사용**: 복원 전후 전환. **생성 영역 표시**: 노란색 = 원본에 없던 픽셀. **빈 공간 강조**: 마젠타
- 파츠를 클릭해 선택한 뒤 **Shift+드래그로 이동**, 회전 슬라이더(중심/위쪽 기준), **원위치**, **선택 단독**, 배경 체크/흰색/검정
- 바로 확인하는 주소:
  `http://127.0.0.1:8765/?char=hukseol_up3x_sel&parts=1&mask=0&orig=0&gap=1&restored=1&move=hair_front:0:-60,hair_back:90:0`
  (`restored=0`으로 바꾸면 복원 전)
- 헤드리스 Chrome으로 복원 전후 화면이 정상 렌더링되는 것을 확인했습니다.

## 환경 변경 기록

- 추가 설치(venv 안에서만):
  - spandrel 0.4.2, diffusers 0.43.0, transformers 5.24.1, bitsandbytes 0.50.2, kornia 0.9.2, pycocotools 2.0.11 (+ 의존성)
- 추가 모델 (`D:\live2d-parts-studio-env`)
  - `models/upscale`: Real-ESRGAN 3종, Real-CUGAN 6종, 약 0.13GB
  - `models/inpaint`: LaMa 2종, 0.41GB
  - `hf_cache`: SD1.5 inpainting fp16 2.1GB, See-through NF4 5.7GB
- See-through 저장소 코드에 넣었던 임시 호환 패치는 **되돌렸습니다**(저장소 상태 깨끗함).
- 시스템 Python, 드라이버, CUDA, 다른 프로젝트는 변경하지 않았습니다. 커밋과 푸시는 하지 않았습니다.
- ⚠️ (당시) **C: 여유 공간이 6.4GB**로 줄었습니다. 후속 정리는 맨 아래 참고(`workspace/` 2.4GB, 주로 업스케일 비교 결과). 필요하면 `workspace/*/upscale/`의 비선정 후보를 지워도 됩니다(재생성 가능).

## 정식 프로그램 개발 추천 여부: **조건부 추천 (범위 축소)**

자동화 가치가 확인된 흐름:
**원본 → CUGAN 3배 → 파서+SAM 분리(원본 해상도) → 마스크 확대 → 얼굴·뒷머리·단색 영역 자동 채우기 → 생성 영역 표시 PSD**

이 흐름을 편집 UI로 묶으면 파츠 분리와 "빈 공간 메우기" 초안 시간을 크게 줄일 수 있을 것으로 봅니다. 실제 작업 시간은 측정하지 않았으므로 미검증입니다.

추천하지 않는 범위:
- 팔, 다리, 치마, 프릴 내부의 형태 생성
- 감은 눈과 입 모양 생성
- SD 계열 생성형 복원

이 부분은 현재 공개 모델로는 그림체를 유지하지 못했습니다. 그림 작업자 협업이나 별도 생성 모델 검증이 먼저 필요합니다.

다음 단계로 진행하기 전에 확인할 것:
1. 복원 후 PSD를 **Photoshop에서 열어** 생성 영역 품질 확인
2. **GPU를 비운 상태**(Chrome, Docker 등 종료)에서 See-through 레이어 분해를 다시 시도. Live2D 특화 생성이 쓸 만한지가 "그림을 안 그리는 사용자" 시나리오의 핵심 변수
3. Cubism으로 가져오기 확인과 실제 작업 시간 측정

## 후속 검증 (2026-12-02) — [10 문서](10-see-through-layer-decomposition.md)

- **디스크**:
  - npm·pip 캐시 정리(사용자 승인)로 C: 여유 공간이 4.83GB에서 13.64GB가 됐습니다.
  - `workspace/`는 삭제 없이 D:로 이전했습니다(정션, 5,331개 해시 일치). 기존 C: 사본 `workspace.__old_*`는 보존 중입니다.
  - 사용자가 PC를 정리한 뒤 C: 여유는 28~30GB입니다.
- **See-through 레이어 분해 — 실행 성공(NF4, 1024까지)**:
  - 이전 실패의 직접 원인은 group offload + NF4 호환성 문제였습니다. 공식 옵션 `--no_group_offload`로 해결됐습니다.
  - 768 성공(6.7분), 1024 성공(흑설 11.5분, 백설 12.6분, GPU 최대 8.0GB). 1280은 VRAM이 넘쳐 시스템 메모리로 밀려나면서 RAM 한계로 중단했습니다.
  - **단독 결과는 원화를 대신할 수 없습니다.** 모든 픽셀을 새로 그리고(원본과 같은 픽셀 0.1% 미만), 1024 정사각형 해상도이며, 귀걸이와 리본 같은 장식이 빠지거나 바뀝니다.
  - **혼합 방식**(원본 픽셀 파츠 + 가려진 곳만 See-through): 정면 차이는 0.14~0.19%입니다. 다리(치마 아래), 목, 뒷머리 전체 형태처럼 **기존 방식이 실패한 곳을 채웠습니다**. 팔(소매 안)은 실패했고, 리본 아래는 리본이 중복 생성됐습니다.
  - block swap용 추가 다운로드는 필요 없어 하지 않았습니다.
- 확인용 이미지: `workspace/<캐릭터>/seethrough/review/` 01~09

**정식 편집 프로그램 개발은 사용자 확인 전까지 진행하지 않습니다.**
