# 10. See-through 레이어 분해 검증 (Phase 5 후속)

작성일 2026-12-02. 흑설·백설 원본으로 **실제 실행에 성공**했습니다(NF4, 1024px까지).

결론 요약:
- **실행**: RTX 3050 8GB에서 공식 옵션 `--no_group_offload`로 768(6.7분)과 1024(11.5~12.6분)가 성공했습니다. 1280은 VRAM이 넘쳐 시스템 메모리로 밀려나면서 RAM이 한계에 닿아 중단했습니다.
- **See-through 단독 결과**: 전체 인상, 색, 의상 구성은 대체로 유지합니다. 다만 모든 픽셀을 새로 그리므로 원본과 같은 픽셀은 0.1% 미만입니다. 해상도는 1024px 정사각형으로 낮아지고, 장식은 빠지거나 바뀝니다(흑설 귀걸이, 백설 긴 파란 리본, 768에서는 흑설 부츠와 머리 리본까지). **원화를 대신해 쓸 수는 없습니다.**
- **혼합 방식**(기존 원본 픽셀 파츠 + 가려진 곳만 See-through): 정면 모습은 원본을 유지합니다(차이 0.14~0.19%). 다리(치마 아래), 목, 뒷머리 전체 형태, 흑설 이마는 **기존 방식이 실패했던 곳을 채웠습니다**. 반면 팔(소매 안)은 실패했고, 리본 아래는 리본이 중복으로 생성됐으며, 백설 얼굴은 기존 push-pull이 더 낫습니다.
- 받아 둔 NF4 모델로 성공했으므로 **block swap용 추가 다운로드(12.5 GiB)는 하지 않았습니다.**

결과 이미지(사용자 확인용): `workspace/<캐릭터>/seethrough/review/` 01~09 (원본 → 기존 파츠 → See-through 분해 → 달라진 곳 → 부위별 확대 → 가려진 영역 복원 비교 → 파츠 이동 비교 → PSD 위치)

## 1. 작업 환경 정리

### 디스크 (2026-12-02)
| 항목 | 처리 | 결과 |
|---|---|---|
| npm 캐시 9.6 GB, pip 캐시 0.13 GB | 사용자 승인 후 정리 | C: 4.83 → 13.64 GB |
| `workspace/` 2.40 GiB (5,331 파일) | **D:로 이동**, 삭제 없음 | `workspace` = 정션 → `D:\live2d-parts-studio-env\workspace` |
| 기존 C: 사본 | `workspace.__old_20261202103130` (2.5 GB) **보존** | 사용자 확인 후 삭제 |
| `pagefile.sys` 48 GB, `hiberfil.sys` 12.7 GB | 건드리지 않음 | 사용자가 프로그램 정리 후 32 GB로 감소 |

사용자가 PC를 정리한 뒤 측정값: C: 30.1 GB, D: 24.9 GB, 사용 가능 RAM 8.1 GB, GPU 사용 2.1 GB. 검증 종료 시: C: 28 GB, D: 25 GB.

### workspace 이전 검증
- `scripts/relocate_workspace.py`: 복사 → 크기·SHA-256 대조(5,331개 일치) → 기존 폴더 이름 변경 → `mklink /J` 정션 생성 → **정션을 통해 다시 전체 대조** → `local.json`에 `workspace_dir` 기록. 소스 코드에 D: 경로는 넣지 않았습니다.
- 처음 시도에서는 탐색기 창이 `workspace\hukseol`을 열고 있어 이름 변경이 거부됐습니다(원래 폴더는 그대로였음). 창을 닫은 뒤 다시 실행했고, 이미 있는 같은 사본은 다시 복사하지 않고 대조만 했습니다.
- 확인 항목:
  - 원본 해시 그대로: 흑설 `37c28b65…`, 백설 `18dbb313…`
  - 테스트 259개 통과(이전 후). 새 작업본 추가 후 320개 통과
  - 뷰어: `/api/characters`, 원본·파츠 PNG 전송 정상, `workspace/../local.json` 접근 차단(404) 유지
  - `coords.test.mjs` 통과
- `backend/app/config.py` `rel()` 보완: 정션을 실제 경로(D:)로 풀어도 `workspace/...` 상대 경로를 돌려줍니다.
- `.gitignore`에 `workspace.__old_*/` 추가.

## 2. 두 모델의 구분

| | See-through **파서** (Phase 1부터 사용) | See-through **레이어 분해** (이번 대상) |
|---|---|---|
| 모델 | SAM-HQ ViT-H 19클래스, `24yearsold/l2d_sam_iter2` | LayerDiff3D(SDXL 기반 확산) + Marigold 깊이 |
| 하는 일 | 보이는 픽셀을 클래스로 **분할만** | 23개 레이어를 **새로 생성**(가려진 부분 포함) + 깊이로 그리는 순서 추정 |
| 원본 픽셀 | 그대로 사용 가능(마스크) | **모든 레이어 픽셀이 새로 생성됨**(보이는 부분도) |
| 이 PC | 성공 (VRAM 2.4 GB, 0.6 s) | **768·1024 성공, 1280 중단** (§5) |

## 3. 공식 저장소·문서 조사 (커밋 `fc4440d`, 2026-11-14)

| 항목 | 내용 | 근거 |
|---|---|---|
| 요구 VRAM | bf16 기본 1280px: 12~16 GB. group offload: ~10 GB. **NF4: ~8 GB(1280)**, `--resolution 1024`로 더 줄임. **block swap(bf16): ~8 GB(1280)** | README Low-VRAM |
| 권장 GPU | 저자 테스트는 주로 3090/4090, "16GB 미만 성능은 보장 못함", NF4는 "실제 8GB 기기에서 테스트 안 함" | 이슈 #3, #1 |
| 해상도 | `--resolution` 기본 1280. 입력을 **정사각형으로 패딩 후 그 크기로 축소**. 몸 1회 + 머리 크롭 1회, 두 번 생성. 최소값이나 배수 제약은 문서에 없음(512, 768 실행 보고 있음). 깊이 `--resolution_depth` 기본 768 | `inference_psd_quantized.py` `run_layerdiff`, 이슈 |
| 정밀도 | **bf16만**. fp16은 "문제가 생길 수 있음"(공식 답변). RTX 3050(Ampere)은 bf16 지원 | 이슈 #1 |
| CPU offload | `--cpu_offload`(diffusers model offload), `--group_offload`(NF4 스크립트 기본 켜짐) | 스크립트 인자 |
| 순차 로딩 | 예. LayerDiff 실행 후 해제 → Marigold 로드 | 스크립트 main |
| CPU 실행 | **불가**. 장치가 `'cuda'`로 고정, NF4(bitsandbytes)는 CUDA 전용. CPU 실행 보고 없음 | 코드, 이슈 검색 |
| 가중치 크기 | NF4: LayerDiff 3.51 GiB + Marigold 1.80 GiB (받아 둠). bf16: 9.46 + 3.05 = 12.5 GiB (안 받음) | HF API |
| Windows | 공식 지원 명시 없음("크로스 플랫폼 설계"). Windows에서 block swap의 safetensors mmap 충돌 보고(미병합 PR #32), NF4 + group offload에서 `cublasCreate` 실패·잘못된 메모리 접근 보고(#11, #52) | 이슈 |
| 라이선스 | 코드 Apache-2.0. 가중치 **OpenRAIL++**(SDXL 계열): 상업적 이용 가능, 사용 제한 조항(불법·유해 용도 금지 등)을 하위 이용자에게도 전달해야 함 | LICENSE, HF 카드 |

### 같은 8GB 사용자 보고 (사용자 보고, 공식 아님)
- **RTX 3050 8GB, Windows 11, RAM 32GB**: `inference_psd_blockswap.py` 기본값, **20분, 최대 7.6 GB** 성공. 저자가 8GB 이하 유지 확인 (PR #16)
- RTX 4070 12GB, Windows 11: 공식 NF4 스크립트 그대로는 **`CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)`**. 호출 순서를 바꾸면 group offload가 4bit 가중치를 옮기다 잘못된 메모리 접근. **`--no_group_offload`로 해결: 1280에서 최대 6.69 GB**, LayerDiff 365 s (이슈 #52)
- RTX 4060 8GB, Windows 10, ComfyUI NF4: 태그 임베딩 캐시 중 CLIP에서 비정상 종료. 저자 답: `cache_tag_embeds`를 `enable_group_offload`보다 먼저 호출 (이슈 #11, 공식 스크립트에는 아직 반영 안 됨)
- 미병합 PR #32: Windows 8GB에서 "NF4 + cpu_offload 768px, 최대 약 4.19 GB"가 안정적이라고 주장(코드 수정 포함, 공식 아님)

## 4. 이전 실패 원인 재분석

이전 기록(07 문서)은 세 번의 실패를 모두 "GPU 메모리 부족"으로 판단했습니다. 다시 확인한 결과는 다음과 같습니다.

| 이전 시도 | 오류 | 재판단 |
|---|---|---|
| NF4 기본(group offload 켜짐) 1280 | `CUBLAS_STATUS_ALLOC_FAILED` | **호환성 문제일 가능성이 높음.** 12GB 카드에서도 같은 오류(#52). 오류 위치는 큰 이미지 계산 전 **첫 텍스트 인코더 호출**(`cache_tag_embeds`) |
| NF4 기본 768 | `CUBLAS_STATUS_INTERNAL_ERROR when calling cublasCreate(handle)` | 같은 위치(파이프라인 구성 중 `cache_tag_embeds`), 같은 원인으로 판단 |
| NF4 + `--cpu_offload` | 장치 불일치 오류 | 공식 경로의 구현 문제(직접 패치 시도 후 되돌림). 공식 수정 없음 |
| (어제 저녁 1024 시도) | 실행 전 PowerShell 인자 처리 오류 | 모델은 실행되지 않음(실행 스크립트 문제) |

오늘 진단(`bnb_diag.py`): GPU에서 bitsandbytes 0.50.2 NF4 Linear 단독 실행은 **정상**(compute capability 8.6, torch 2.14.1+cu130). 따라서 "bitsandbytes가 이 GPU에서 아예 안 된다"는 아닙니다. 문제는 **group offload와 4bit 가중치의 조합**으로 좁혀집니다.

다만 메모리도 빠듯합니다. 이 PC는 화면 출력용 GPU를 함께 쓰므로(WDDM) 다른 앱이 VRAM 약 3.0~3.7 GB를 차지합니다(오늘 nvidia-smi 2,971 MiB, CUDA가 보고한 여유 7,201 MiB). 시스템 RAM도 사용 가능 1.9 GB, 확약 72.5/85.8 GB로 거의 찼습니다. 따라서 두 원인이 겹친 상태로 판단했습니다.

**실행으로 확인(오후):** 공식 옵션 `--no_group_offload`만 추가하자 이전에 멈췄던 `cache_tag_embeds`를 통과해 768과 1024가 끝까지 실행됐습니다. 즉 이전 실패의 **직접 원인은 group offload + NF4 호환성 문제**였습니다. 메모리 부족은 1280에서만 실제 한계로 나타났습니다(§5). 공식 코드는 수정하지 않았습니다.

## 5. 실행 결과 (흑설 원본 우선, NF4, `--no_group_offload --resolution_depth 512`)

실행기: `scripts/run_seethrough.py`. 공식 스크립트를 수정 없이 하위 프로세스로 실행하고, 원본의 **복사본**을 입력합니다. 1초마다 RAM, 디스크, GPU를 감시하며 RAM 2 GB, 디스크 5 GB 아래로 떨어지면 강제 종료합니다. 결과는 `workspace/<캐릭터>/seethrough/<run>/`에 저장됩니다(D:).

| 캐릭터 | 해상도 | 결과 | 시간 | GPU 최대(전체 / 증가분) | torch 최대 | 프로세스 RAM | 최소 여유 RAM |
|---|---|---|---|---|---|---|---|
| 흑설 | 768 | **성공** | 403 s (LayerDiff 355 s) | 7,591 MiB / +5,555 | 4.31 GB | 3.4 GB | 4.7 GB |
| 흑설 | 1024 | **성공** | 692 s (LayerDiff 641 s) | 8,008 MiB / +6,366 | 5.35 GB | 3.3 GB | 3.2 GB |
| 흑설 | 1280 (1차) | 중단 | 89 s | 7,838 MiB | – | 4.0 GB | 1.8 GB (제 혼합 처리와 동시 실행한 탓) |
| 흑설 | 1280 (2차, 단독) | **중단** | 599 s, 13/30 단계 | 7,981 MiB | – | 4.3 GB | 2.0 GB |
| 백설 | 1024 | **성공** | 758 s (LayerDiff 710 s) | 7,919 MiB / +7,056 | 5.35 GB | 3.3 GB | 3.2 GB |

- 1280 중단 원인: 단계당 35~39초로, 1024(11초)에서 예상되는 약 18초의 두 배였습니다. GPU 메모리가 가득 차(7.98/8.19 GB) Windows가 공유 시스템 메모리로 넘긴 것으로 보이며(WDDM), 그 과정에서 사용 가능 RAM이 2 GB까지 떨어졌습니다. 다 돌았다면 약 40분이 걸렸을 것입니다. **이 PC의 실용 최대는 1024**입니다.
- 1024에서도 GPU 전체가 8.0 GB로 거의 한계입니다. 화면 출력용 VRAM을 쓰는 앱(Chrome 등)을 다시 열면 실패할 수 있습니다.
- CPU 실행: 코드상 불가(CUDA 고정).
- 공식 PSD: 1024×1024 정사각형(좌우 투명 여백 포함), 24레이어(`back hair, handwear-r/l, legwear, footwear, eyebrow-l/r, neck, bottomwear, topwear, headwear, eyelash-r/l, ears-l/r, eyewhite-r/l, face, nose, mouth, earwear, irides-r/l, front hair`). 옆머리, 리본, 소매가 따로 나뉘지 않습니다.

## 6. 원본 디자인이 얼마나 바뀌는가 (See-through 단독)

`scripts/seethrough_analyze.py`: 공식 재구성 이미지(`reconstruction.png`)를 원본 캔버스(1049×1500)로 되돌려 원본과 비교합니다. "해상도만 낮췄을 때"(원본 → 같은 해상도로 축소 → 확대)를 함께 계산해 단순 해상도 손실과 디자인 변화를 구분합니다. 수치는 RGB 채널 최대 차이 기준이고, 32 초과를 "달라짐"으로 셉니다.

| | 흑설 768 | 흑설 1024 | 백설 1024 | (참고) 해상도만 낮춤, 흑설 1024 |
|---|---|---|---|---|
| 실루엣 일치(IoU) | 0.930 | 0.988 | 0.979 | – |
| 원본과 똑같은 픽셀 | 271 / 약 87만 | 645 | 477 | – |
| 평균 차이 | 39.7 | 22.4 | 24.7 | 3.5 |
| 달라진 픽셀 비율 | 23.4% | **14.6%** | **16.3%** | 0.7% |

부위별 달라진 비율(흑설 1024, 해상도만 낮췄을 때는 괄호): 얼굴 21%(3%), **눈 46%(5%)**, 앞·옆머리 16%(0%), 상의·소매 11%(1%), 리본 44%(2%), 치마·프릴 6%(0%), 팔·손 22%(2%), 다리·신발 12%(1%).

눈으로 확인한 차이(`review/04`, `05`):
- **유지되는 것**: 얼굴형, 눈 색(흑설 빨강, 백설 파랑), 머리색과 큰 흐름, 의상 구성(코르셋 끈, 치마 단, 소매 버클, 가터), 1024에서는 부츠 끈과 리본까지
- **바뀌거나 사라지는 것**:
  - 흑설: 별 모양 귀걸이 없어짐. 앞머리와 얼굴 경계가 계단처럼 각짐(머리 부분을 따로 생성해 붙이는 과정). 코에 흰 줄. 눈 속 하이라이트와 속눈썹이 단순해짐. 768에서는 머리 리본이 흰 프릴로 바뀌고 부츠 장식이 사라짐
  - 백설: **긴 파란 머리 리본이 사라짐**. 전체적으로 더 밝고 흐려짐
  - 공통: 귀가 원본에서는 머리에 가려 안 보이는데 새로 그려 넣음(가려진 부분이라 정면에는 안 보임). 목 레이어는 단순한 분홍 사각형에 가까움. 뒷머리는 원본보다 밝고 푸름(흑설 생성부 평균 RGB 99/90/106, 원본 87/71/84)
- **결론: See-through 결과를 그대로 원화로 쓰면 캐릭터 디자인이 바뀝니다.** 원본 픽셀 보존이 필요한 이 프로젝트에서는 가려진 영역 후보로만 쓸 수 있습니다.

## 7. 혼합 방식: 기존 파츠 + 가려진 곳만 See-through

`scripts/seethrough_hybrid.py`. 기존 작업본(`<캐릭터>_up3x_sel`, CUGAN 3배)은 건드리지 않고, 복사본 `<캐릭터>_up3x_st`에서 작업했습니다.
- See-through 레이어를 원본 좌표로 되돌린 뒤 3배 작업본 크기로 확대합니다. 1024px 생성물을 약 4.4배 확대하는 셈이라 생성부는 흐립니다.
- 채우는 범위 = See-through 레이어 ∩ 원본 실루엣 안 ∩ **우리 레이어 순서상 위 파츠에 가려진 곳**. 따라서 정면에서는 생성 픽셀이 보이지 않아야 합니다.
- 보이는 원본 픽셀은 `merge_restored()`가 바꾸지 않습니다(전 파츠 검사: `visible_unchanged=True`, 생성 마스크 밖 추가 픽셀 없음).
- **가리는 파츠 복제 필터**: See-through는 가려진 자리에 앞의 파츠(리본, 소매)를 한 번 더 그리는 경우가 많았습니다. 생성 픽셀 색이 그 자리 원본(=가리는 파츠)과 24 이내로 같으면 버립니다. 뒷머리에는 적용하지 않습니다(앞머리와 색이 같은 게 정상). 필터 전에는 "팔"이 소매 복제였고 "리본 아래"가 리본 복제였습니다. 이 경우 빈 곳 수치는 좋아 보이지만 실제로는 잘못된 결과입니다.
- 귀(ears)는 원본 디자인에 없는 요소라 얼굴 채우기에서 제외했습니다.

### 부위별 판정 (1024, `review/06`)

| 부위 | 흑설 | 백설 | 기존 Phase 5와 비교 |
|---|---|---|---|
| 얼굴(앞머리 아래 이마) | **좋음**: 깨끗한 피부, 앞머리 그림자 포함 | 부족: 이마에 머리 가닥이 생성되고 필터로 구멍 남음 | 흑설은 비슷하거나 약간 나음, 백설은 push-pull이 나음 |
| 뒷머리 | 전체 형태 생성(LaMa보다 넓음). 색이 밝고 푸름 | 전체 형태 생성, 자연스러움 | 형태는 See-through, 색은 둘 다 원본과 다름 |
| 다리(치마 아래) | **좋음**: 허벅지·스타킹 윗부분 생성 | **좋음** | 기존 방식은 **실패**했던 곳 |
| 목(머리·초커 아래) | 단순한 피부 | 단순한 피부 | 기존 방식 없음 |
| 상의·치마(리본 아래) | 부분: 리본 조각이 일부 남음 | 실패에 가까움: 리본 복제가 필터를 통과(원본과 색 차이 >24) | 기존 방식도 실패 |
| 팔(소매 안) | **실패**: See-through는 소매 안 팔을 따로 만들지 않음(소매+팔이 한 레이어) | 실패 | 둘 다 실패. **최종 선택에서 제외** |

### PSD (`review/09_PSD_위치.txt`)
- `workspace/<캐릭터>_up3x_st/exports/<캐릭터>_up3x_st_restored_photoshop.psd` (흑설 47.8 MB, 백설 55.1 MB) / `_cubism.psd`
- 생성 픽셀이 있는 레이어 이름에는 `__RESTORED_unreviewed`가 붙습니다. 숨김 그룹 `_Generated_Area`(생성 영역, 노랑)와 `_Original_Parts_Review`(원본 보이는 부분만)가 함께 들어 있습니다.
- psd-tools 재검증: 캔버스, RGB 8bit, 레이어 순서, 위치, 픽셀·알파 모두 통과. Cubism lint 통과.
- 정면 합성과 원본의 차이(>8): **흑설 0.19%, 백설 0.14%**. 기존 Phase 5의 0.51%보다 작습니다.
- 다리 좌우(`leg_r`, `leg_l`)는 생성 마스크 파일 하나를 함께 씁니다(`_Generated_Area`의 GEN_leg_r에 양쪽 다리가 표시됨).
- Photoshop과 Cubism에서 실제로 열어 보지는 않았습니다(**미검증**).

## 8. 파츠 이동 전후 (`review/07`, 3배 작업본 픽셀 기준 빈 곳 수)

`scripts/seethrough_move_sheet.py`. 단순 이동·회전 미리보기이며 Live2D 변형이 아닙니다. 빈 곳 = 원본에서 보이던 픽셀 중 이동 후 비게 된 곳입니다.

| 움직임 | 흑설: 파츠만 / Phase 5 / See-through 혼합 | 백설: 파츠만 / Phase 5 / See-through 혼합 |
|---|---|---|
| 앞머리 올리기 | 20,704 / 0 / 0 | 24,560 / 0 / 0 |
| 뒷머리 흔들기 | 255,008 / **98,384** / 142,272 | 240,512 / **99,568** / 118,816 |
| 고개 돌리기 | 55,744 / **3,680** / 8,400 | 61,120 / 15,600 / **11,040** |
| 팔 들기 | 111,296 / 96,384 / 39,328 (*) | 108,688 / 95,056 / 29,968 (*) |
| 허리 리본 흔들기 | 16,928 / 16,816 / **0** (**) | 39,808 / 39,808 / **5,568** (**) |
| 치마 흔들기 | 26,304 / 26,144 / **16,784** | 60,976 / 60,960 / **47,584** |

- (*) 팔 자체는 복원하지 않았습니다. 팔 뒤의 몸통, 뒷머리, 다리가 생성돼 줄어든 것입니다.
- (**) 리본 아래 치마·상의를 채운 결과입니다. 리본 복제 조각이 일부 섞여 있습니다(흑설은 회색 세로줄).
- 뒷머리 흔들기에서 See-through가 Phase 5보다 빈 곳이 많은 이유: 혼합은 원본 실루엣 안에서만 채우는데, LaMa 복원은 머리 바깥 가장자리까지 채워져 있었습니다.

## 9. 결론과 판단 자료

**See-through 레이어 분해는 이 PC에서 쓸 수 있습니다(1024까지, 12분 내외).** 다만 쓰는 방식이 중요합니다.

1. **그대로 쓰는 경우(공식 PSD)**: 파츠 분리와 가려진 부분까지 한 번에 나오지만, 모든 픽셀이 새로 그려집니다. 해상도는 1024 정사각형으로 낮아지고, 귀걸이·리본·눈 디테일 등 디자인이 달라집니다. 원화 보존이 목적이면 **부적합**합니다.
2. **혼합 방식(이번 검증)**: 정면은 원본 그대로이고, 움직일 때 드러나는 곳만 생성 픽셀이 보입니다. 기존 방식으로 못 하던 **다리(치마 아래), 목, 뒷머리 전체 형태**를 채웁니다. 팔(소매 안)과 리본 아래는 여전히 수작업이 필요합니다.
3. **부위별로 고르는 방식**이 현실적입니다(검증 결과에 따른 제안):
   - 얼굴 이마: 흑설은 See-through, 백설은 push-pull
   - 뒷머리: See-through 형태에 원본 색으로 보정 필요(Photoshop 색조 보정, 자동화 가능성 있음, 미검증)
   - 다리, 목: See-through
   - 팔, 리본 아래: 수작업
4. 생성 영역은 1024px에서 확대한 것이라 3배 작업본(3147×4500)에서는 흐립니다. 움직임이 작은 곳은 문제가 적고, 크게 드러나는 곳은 보정이 필요합니다.
5. 자원: 1024에서 GPU가 8 GB 한계에 붙습니다. 정식 프로그램에 넣으려면 실행 전에 VRAM을 확인하고, 실패하면 768로 낮추는 대비가 필요합니다. 1280 이상 또는 bf16은 12 GB 이상 GPU가 필요하다고 봅니다(보고 기준).

## 10. 결과물 위치

| 내용 | 경로 |
|---|---|
| 사용자 확인용 이미지 01~09 | `workspace/hukseol/seethrough/review/`, `workspace/baekseol/seethrough/review/` |
| See-through 원본 출력(레이어, PSD, 깊이) | `workspace/<캐릭터>/seethrough/nf4_<해상도>/out/<캐릭터>/`, `.../out/<캐릭터>.psd` |
| 원본 좌표로 되돌린 레이어, 분석 | `.../nf4_<해상도>/layers/`, `analysis.json`, `run.json`, `sheet_*.png` |
| 혼합 작업본 | `workspace/<캐릭터>_up3x_st/` (`SEETHROUGH.json`, `restoration/*/seethrough_nf4_*/`, `restoration/selected.json`) |
| 혼합 PSD | `workspace/<캐릭터>_up3x_st/exports/*_restored_{photoshop,cubism}.psd` |
| 비교 이미지 | `workspace/<캐릭터>_up3x_st/previews/st_restore_sheet.png`, `st_move_sheet.png` |

실행 순서:
```powershell
python scripts/run_seethrough.py --character hukseol --mode nf4 --resolution 1024 --extra "--no_group_offload --resolution_depth 512"
python scripts/seethrough_analyze.py --character hukseol --run nf4_1024
python scripts/seethrough_hybrid.py  --character hukseol --run nf4_1024 --base hukseol_up3x_sel --new hukseol_up3x_st
python scripts/build_restored.py --character hukseol_up3x_st --select "face=face/seethrough_nf4_1024,hair_back=hair_back/seethrough_nf4_1024,body_top=body_under_ribbon/seethrough_nf4_1024,skirt=skirt_under_ribbon/seethrough_nf4_1024,leg_r=legs_under_skirt/seethrough_nf4_1024,leg_l=legs_under_skirt/seethrough_nf4_1024,neck=neck/seethrough_nf4_1024"
python scripts/seethrough_restore_sheet.py --base hukseol_up3x_sel --new hukseol_up3x_st
python scripts/seethrough_move_sheet.py    --base hukseol_up3x_sel --new hukseol_up3x_st
```
`build_restored.py --select`의 키가 파츠 id이면 그 레이어에 적용합니다(예: `leg_l=legs_under_skirt/...`). 기존 호출 방식은 그대로 동작합니다.

## 11. 변경 기록
- 추가 스크립트: `relocate_workspace.py`, `run_seethrough.py`, `seethrough_analyze.py`, `seethrough_hybrid.py`, `seethrough_restore_sheet.py`, `seethrough_move_sheet.py`
- 수정: `backend/app/config.py`(`rel()`), `scripts/build_restored.py`(선택 키), `.gitignore`, `local.json`(`workspace_dir`)
- See-through 저장소 코드는 수정하지 않았습니다. 추가 다운로드와 설치는 없습니다.
- 시스템 설정은 변경하지 않았고, 다른 프로그램을 종료하지 않았습니다. 커밋과 푸시는 하지 않았습니다.
