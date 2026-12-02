# 11. 확보한 기술과 파츠별 권장 복원 방식 (PoC 정리)

작성일 2026-12-02. Phase 0~5와 See-through 검증을 마친 시점의 정리입니다. **AI 기술 검증은 여기서 마칩니다.** 추가 모델 설치와 1280px 실행은 하지 않습니다. 정식 프로그램 개발은 아직 시작하지 않았습니다.

## 1. 작업 환경 최종 상태

- `workspace/`는 D:로 연결된 정션입니다(`D:\live2d-parts-studio-env\workspace`).
  - 최종 확인: C: 백업의 5,331개 파일 전부가 D:에 바이트 단위로 같았고, D:에는 See-through 결과 1,004개가 더 있습니다.
  - 확인 후 C: 백업 `workspace.__old_20261202103130`을 삭제했습니다. 삭제 전에 정션이나 링크가 아닌 실제 폴더이고, 내부에도 링크가 없음을 확인했습니다.
  - C: 여유 공간은 30GB입니다.
- 원본 해시(변경 없음): 흑설 `37c28b6583b3eff3…`, 백설 `18dbb3132ca29cfb…`
- 테스트 320개 통과. Phase 0~5와 See-through 결과물은 모두 보존돼 있습니다.

## 2. 확보한 기술

| 단계 | 기술 | 상태 | GPU / CPU |
|---|---|---|---|
| 원본 관리 | 읽기 전용, SHA-256 기록, 작업본에 출처 기록(`SOURCE.json`) | 확보 | – |
| 업스케일 | Real-CUGAN conservative 3배(1049×1500 → 3147×4500), 타일 처리, 알파는 별도 Lanczos, 내부 알파 252~253 유지 | **확보** | GPU 3 s / CPU 26 s |
| 자동 분리 | See-through 파서(19클래스, 클릭 없이 머리·얼굴·의상·다리) | 확보 | GPU 0.6 s / CPU 11 s |
| 클릭 분리 | SAM 2.1 Small(+점, −점, 박스, 이전 마스크로 수정), 좌우 분리, 세부 파츠 | 확보 | GPU / CPU 모두 |
| 마스크 조합 | 합·교·차집합, 작은 조각 제거, 팽창·침식, 레이어 순서 배타 할당, `_unassigned` | 확보 | CPU |
| 파츠 추출 | 원본 픽셀을 바이트 단위로 유지(같은 캔버스, 같은 좌표) | **확보(테스트됨)** | CPU |
| 고해상도 마스크 | 원본 해상도 마스크를 부드럽게 확대 + 눈·얼굴만 확대본에서 재분리 | 확보 | – |
| 눈 세부 | 흰자, 홍채, 동공, 위 속눈썹 초안 | 초안 수준 | CPU |
| 복원(채우기) | push-pull, OpenCV Telea/NS, LaMa(일반/애니), See-through 혼합 | **부위별로 다름**(§3) | LaMa GPU ≤1.1 s, See-through GPU 12분 |
| 복원 원칙 | 보이는 원본 픽셀 불변, 생성 영역 마스크 별도 저장, `unreviewed` 표시 | **확보(테스트됨)** | – |
| 이동 검증 | 파츠 이동·회전 시 빈 곳 계산과 비교 이미지, 뷰어(이동, 회전, 빈 곳 강조, 생성 영역 표시) | 확보(단순 변형, Live2D 변형 아님) | CPU / 브라우저 |
| PSD 출력 | Photoshop용(원본/복원 구분, 생성 영역 그룹), Cubism용(선정 파츠만), psd-tools 재검증, Cubism lint | 확보(**Photoshop·Cubism에서 열어 보지는 않음**) | CPU(Node) |

검증에서 제외된 기술:
- SD1.5 생성형 복원: 새 눈과 머리카락을 그려 캐릭터가 바뀜
- See-through 단독 사용: 모든 픽셀이 새로 그려지고 장식이 빠짐
- 1280px 이상 See-through: 이 PC의 8GB GPU에서 메모리 부족

## 3. 파츠별 권장 복원 방식

"가려진 곳"은 앞 파츠가 움직일 때 드러나는 영역입니다. 모든 방법은 보이는 원본 픽셀을 바꾸지 않고 가려진 곳만 채웁니다.

| 파츠(가려진 곳) | 권장 방식 | 근거 | 수작업 필요도 |
|---|---|---|---|
| 얼굴: 앞머리 아래 이마 | 흑설 **See-through 혼합** / 백설 **push-pull** | 둘 다 앞머리를 올려도 빈 곳 0. 백설 See-through는 이마에 머리 가닥이 생성됨 | 낮음(앞머리 선 조각 정리) |
| 얼굴: 눈·입 아래 피부 | push-pull | 단색 피부라 자연스러움 | 낮음 |
| 뒷머리 | 작은 흔들림: **LaMa 애니** / 큰 움직임: **See-through 혼합 + 색 보정** | 흔들기 빈 곳 LaMa 98k vs See-through 142k. See-through는 전체 형태가 좋지만 색이 밝고 푸름 | 중간(정수리 형태, 색) |
| 목(머리·초커 아래) | **See-through 혼합** | 기존 방식은 없음. 단순 피부 | 낮음 |
| 상의(가슴 리본 아래) | **LaMa 애니** | See-through는 리본을 복제함 | 중간 |
| 치마(허리 리본 아래) | **수작업**(흑설은 See-through 혼합을 초안으로) | 기존 실패. See-through는 리본 조각이 섞임 | 높음 |
| 다리(치마 아래) | **See-through 혼합** | 허벅지와 스타킹 윗부분 생성. 기존 방식은 실패 | 낮음~중간 |
| 팔(소매 안) | **수작업** | LaMa는 소매색으로 채움. See-through는 소매와 팔이 한 레이어 | 높음 |
| 손목, 프릴 안쪽 | **수작업** | 두 방법 모두 개선 없음 | 높음 |
| 눈 세부(흰자, 홍채, 속눈썹) | 자동 분리 초안 + 수정 | 원본에서 분리는 가능 | 중간 |
| 감은 눈, 입 벌림, 치아, 혀 | **수작업(새로 그림)** | 원본에 없음. 생성 모델은 그림체를 바꿈 | 높음 |
| 리본, 장식 자체의 뒷면 | 수작업 | 원본에 정보 없음 | 높음 |

주의:
- See-through 생성부는 1024px에서 확대한 것이라 3배 작업본에서는 흐립니다.
- 생성 결과는 모두 `unreviewed` 상태입니다. Photoshop 확인 전에는 완성본으로 취급하지 않습니다.

## 4. Photoshop 검증용 PSD

먼저 볼 파일은 **혼합 PSD**입니다. 이번까지의 최종 결과로, 3147×4500이며 생성 픽셀이 포함돼 있습니다.

| | 흑설 | 백설 |
|---|---|---|
| **1. See-through 혼합 (주 검토 대상)** | `workspace/hukseol_up3x_st/exports/hukseol_up3x_st_restored_photoshop.psd` (45.6 MB) | `workspace/baekseol_up3x_st/exports/baekseol_up3x_st_restored_photoshop.psd` (52.6 MB) |
| 2. Phase 5 복원 (비교용) | `workspace/hukseol_up3x_sel/exports/hukseol_up3x_sel_restored_photoshop.psd` (40.0 MB) | `workspace/baekseol_up3x_sel/exports/baekseol_up3x_sel_restored_photoshop.psd` (45.9 MB) |
| 3. 복원 전 3배 파츠 | `workspace/hukseol_up3x_sel/exports/hukseol_up3x_sel_photoshop.psd` (34.1 MB) | `workspace/baekseol_up3x_sel/exports/baekseol_up3x_sel_photoshop.psd` (39.4 MB) |
| 4. 원본 해상도 파츠(Phase 3) | `workspace/hukseol/exports/hukseol_photoshop.psd` (5.0 MB) | `workspace/baekseol/exports/baekseol_photoshop.psd` (5.9 MB) |
| 5. See-through 공식 출력(참고, 전부 생성) | `workspace/hukseol/seethrough/nf4_1024/out/hukseol.psd` (1024², 5.8 MB) | `workspace/baekseol/seethrough/nf4_1024/out/baekseol.psd` (1024², 6.0 MB) |

- 프로젝트 폴더 기준 경로입니다. 실제 파일은 `D:\live2d-parts-studio-env\workspace\...`에 있습니다(정션이라 두 경로 모두 열림).
- 각 PSD 옆에 `_cubism.psd`가 있습니다. 같은 구성이며 검수용 레이어가 없습니다.

PSD 구성(1, 2번):
- 레이어 이름 끝 `__RESTORED_unreviewed`: 생성 픽셀이 들어간 파츠
- 숨김 그룹 `_Generated_Area`: 파츠별 생성 영역(노란색 반투명)
- 숨김 그룹 `_Original_Parts_Review`: 같은 파츠의 원본 보이는 부분만
- 맨 위 `_Unassigned_review`: 어느 파츠에도 배정되지 않은 원본 픽셀
- 맨 아래 숨김 잠금 `Reference_Original`: 작업본 원화 전체

## 5. Photoshop에서 확인할 항목

1. **열기**: 파일이 오류 없이 열리는지, 캔버스 3147×4500, RGB 8비트, 레이어와 그룹 이름이 보이는지
2. **정면 모습**: 기본 상태 그대로 원화와 같아 보이는지. `Reference_Original`을 켜고 끄며 비교합니다. 자동 검사 차이는 흑설 0.19%, 백설 0.14%이고 주로 경계선입니다.
3. **생성 영역 위치**: `_Generated_Area`를 켜서 노란 부분이 "가려져 있던 곳"에만 있는지 확인합니다.
4. **움직였을 때 품질**: 앞 파츠(앞머리, 리본, 치마, 머리 묶음)를 숨기거나 이동 도구로 옮겨 드러나는 부분을 봅니다.
   - 이마: 앞머리 선 조각이 남았는지
   - 뒷머리: 정수리 형태와 색이 원본과 맞는지
   - 다리: 허벅지와 스타킹 경계가 자연스러운지
   - 리본 아래: 리본 조각이 남았는지
5. **흐림**: 생성 부분이 주변 원본보다 흐린지(1024px 생성물을 확대함). 실제로 움직일 범위에서 눈에 띄는지
6. **누락 파츠**: `_Unassigned_review` 픽셀이 중요한 부분인지(머리카락 끝, 장식)
7. **알파**: 원본은 내부 알파가 252~253입니다. 파츠 겹침에서 비치는 문제가 없는지
8. **수정 후 저장**: 레이어 이름과 순서를 유지한 채 수정·저장이 되는지. 향후 "Photoshop 수정 파츠 재가져오기" 기능의 기준이 됩니다.
9. (가능하면) 같은 파일의 `_cubism.psd`를 Live2D Cubism Editor에서 가져오기 해 보기. 아직 미검증입니다.

확인 결과는 파츠별로 "그대로 사용 / 약간 수정 / 다시 그림"으로 적어 주시면 §3 권장 방식을 확정하는 데 씁니다.

## 6. 향후 정식 프로그램 방향과 PoC 결과 대응 (참고, 개발은 시작하지 않음)

| 예정 기능 | PoC에서 확보한 것 | 남은 과제 |
|---|---|---|
| 원화 업스케일 | Real-CUGAN 3배, 비교 도구 | UI에서 선택, 원본/작업본 구분 표시 |
| AI 자동 분리 | See-through 파서 19클래스 | 좌우, 앞/옆/뒷머리는 클릭 분리로 보완 |
| 클릭 기반 세부 분리 | SAM 2.1 Small 프롬프트(+/−점, 박스, 이전 마스크) | 편집 UI, 실행 취소 |
| 마스크 수동 편집 | 마스크 연산 함수 | 브러시·지우개 UI(미구현) |
| 파츠별 복원 방식 선택 | push-pull, LaMa, See-through 혼합, `selected.json` 구조 | 방식 미리보기와 비교 UI |
| 복원 영역 검수 | 생성 마스크, `unreviewed` 상태, 비교 이미지 | 승인/반려 흐름 |
| 파츠 이동·회전 검증 | 뷰어(이동, 회전, 빈 곳 강조), 이동 비교 시트 | 메시 변형은 범위 밖(Cubism 담당) |
| Photoshop 수정 파츠 재가져오기 | psd-tools 읽기와 레이어 이름·위치 검증 | **미검증**: Photoshop 저장 PSD 재가져오기 테스트 필요 |
| PSD 출력 | ag-psd 작성 + 재검증 + Cubism lint | 실제 Photoshop·Cubism 열기 확인 |
| CPU·GPU 실행 | 업스케일·분리·LaMa는 CPU 가능. See-through는 GPU 전용(8GB, 1024 한계) | 장치 자동 선택, VRAM 확인 후 해상도 낮추기 |
