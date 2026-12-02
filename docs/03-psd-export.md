# Phase 3 — PSD 생성 및 검증

## 1. 방식

- 작성: **ag-psd 34.2.3** (Node, MIT), PNG 디코딩은 pngjs 7.0.0 → `tools/psd-export/write-psd.mjs`
  - 레이어마다 실제 픽셀 bbox만 잘라 `left/top`을 원본 좌표로 기록합니다. PSD에서 레이어를 옮기지 않아도 원래 위치에 놓입니다.
  - 8bit/채널, RGB, 레이어 그룹, 숨김, 잠금(`protected`), 합성 이미지(레이어를 직접 합성해서 넣음, 썸네일 생략)
- 검증: **psd-tools 1.27.0** (Python)으로 작성기와 독립적으로 다시 읽음 → `backend/app/exporters/psd.py` `verify_psd`, `cubism_lint`, `scripts/export_parts.py` `composite_check`
- PNG 확장자만 바꾸는 방식은 쓰지 않았습니다.

## 2. 생성 파일

| 파일 | 크기 | 레이어 | 용도 |
|---|---|---|---|
| `workspace/hukseol/exports/hukseol_photoshop.psd` | 5.00 MB | 30 (파츠 28 + `_Unassigned_review` + `Reference_Original`) | Photoshop 작업용 |
| `workspace/hukseol/exports/hukseol_cubism.psd` | 3.10 MB | 28 | Cubism 가져오기 검증용 |
| `workspace/baekseol/exports/baekseol_photoshop.psd` | 5.94 MB | 31 (파츠 29 + 2) | Photoshop 작업용 |
| `workspace/baekseol/exports/baekseol_cubism.psd` | 3.65 MB | 29 | Cubism 가져오기 검증용 |

검증 결과 원본: `workspace/<캐릭터>/exports/psd-verification.json`, 레이어 구성: `*.manifest.json`

### 레이어 구조 (위 → 아래, 백설 기준. 흑설은 Garter 없음, Neck → Neck_Choker)

```
_Unassigned_review          (Photoshop용만, 표시, 미배정 원본 픽셀)
Hair_Ribbon_Flower
Hair_Front
Hair_Side/        Hair_Side_L, Hair_Side_R
Eyebrows
Eyes/             Eye_L, Eye_R
Mouth
Face
Neck
Accessories/      Earrings, Ribbon_Chest, Ribbon_Waist, Garter
Arms/             Sleeve_L, Sleeve_R, Hand_L, Hand_R, Arm_Upper_L, Arm_Upper_R
Body_Top
Skirt/            Skirt, Skirt_Frill_Petticoat, Skirt_Drape
Legs/             Shoe_L, Shoe_R, Leg_L, Leg_R
Hair_Back
Reference_Original          (Photoshop용만, 숨김 + 잠금)
```
L/R은 캐릭터 본인 기준입니다(화면 왼쪽 = R).

## 3. 다시 읽어 검증한 결과 (psd-tools)

| 항목 | 흑설 PS | 흑설 Cubism | 백설 PS | 백설 Cubism |
|---|---|---|---|---|
| 캔버스 1049×1500 | ✅ | ✅ | ✅ | ✅ |
| RGB / 8bit | ✅ | ✅ | ✅ | ✅ |
| 레이어 수 | ✅ | ✅ | ✅ | ✅ |
| 레이어 이름과 순서 | ✅ | ✅ | ✅ | ✅ |
| 그룹 6개 유지 | ✅ | ✅ | ✅ | ✅ |
| 레이어 위치 = 파츠 bbox | ✅ | ✅ | ✅ | ✅ |
| 레이어 픽셀과 알파 = 파츠 PNG | ✅ | ✅ | ✅ | ✅ |
| 참조 레이어 숨김 | ✅ | (없음) | ✅ | (없음) |
| **전체 레이어 합성 = 원본 (바이트 일치)** | ✅ 겹침 0 | – | ✅ 겹침 0 | – |

### Cubism용 PSD 정적 점검 (`cubism_lint`)

두 캐릭터 모두 **통과**: 이름 중복 없음, 이름 모두 ASCII, 빈 레이어 없음, 숨김 레이어 없음, 블렌드 모드 모두 Normal, 불투명도 100%, 클리핑 없음, 레이어 효과 없음, 참조 레이어와 미배정 레이어 없음.

Cubism용 PSD에는 `_Unassigned`가 없으므로 합성 결과가 원본과 미세하게 다릅니다(알파 가중 0.64% / 1.14%의 픽셀이 빠짐).

## 4. 미검증 항목 (숨기지 않음)

| 항목 | 상태 |
|---|---|
| Adobe Photoshop에서 실제로 열기 | **미검증**: Photoshop을 실행하지 않음. Creative Cloud 관련 프로세스가 실행 중인 것만 봤고, Photoshop 설치 여부는 확인하지 않음 |
| 레이어 잠금이 Photoshop에서 실제로 잠금으로 표시되는지 | **미검증**: ag-psd `protected` 플래그를 기록함. psd-tools로는 잠금 여부를 확인하지 않음 |
| Live2D Cubism Editor로 가져오기 | **미검증**: Cubism 미실행. 위 점검은 정적 검사일 뿐임 |
| Cubism에서 그룹 처리 | **미검증** |

**확인 방법 (사용자)**:
1. Photoshop에서 `hukseol_photoshop.psd`를 열어 레이어 패널의 그룹, 순서, 위치와 `Reference_Original`의 숨김·잠금을 확인합니다.
2. Cubism Editor에서 `*_cubism.psd`를 드래그해 가져오고, 레이어가 ArtMesh로 들어오는지 확인합니다.
